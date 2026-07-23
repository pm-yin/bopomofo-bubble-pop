const canvas = document.querySelector("#canvas");
const ctx = canvas.getContext("2d");

// 黑底 GPU 彩墨層，放在泡泡 Canvas 後方。
const inkFrame = document.createElement("iframe");
inkFrame.src = "./ink-fluid.html";
inkFrame.title = "彩色墨水流體層";
inkFrame.setAttribute("aria-hidden", "true");
Object.assign(inkFrame.style, {
  position: "fixed",
  inset: "0",
  width: "100%",
  height: "100%",
  border: "0",
  zIndex: "0",
  pointerEvents: "none"
});
document.body.insertBefore(inkFrame, canvas);
Object.assign(canvas.style, {
  position: "fixed",
  inset: "0",
  zIndex: "1",
  background: "transparent"
});

const balls = [];
// 畫面預計覆蓋率達到這個比例就停止生成新泡泡（數字越小，越快停止、越快進入破裂階段）
const stopFillRatio = 0.92;

/*
  泡泡輪廓沒有受擠壓的地方，會比 radius 再鼓出去一點
  （看起來比較飽滿柔軟），實際畫出來最大會到
  radius * plushBulge。任何「讓泡泡留在畫面內」的邊界檢查
  都要用這個鼓起後的半徑，不然邊緣會被螢幕邊框切掉一截。
*/
const plushBulge = 1.085;

// ============================================
// 泡泡「生成速度」在這裡調整：
// 數字越小，生成間隔越短，泡泡出現得越快；
// 數字越大，生成間隔越長，泡泡出現得越慢。
// 單位是秒（每隔多久嘗試生成一顆新泡泡）。
// ============================================
const spawnInterval = 0.11;

let width = 0;
let height = 0;
let lastTime = performance.now();
let spawnTimer = 0;
let stopped = false;

// 先把整個畫面填到很密，再允許任何泡泡破裂。
const denseHoldDuration = 0.5; // 畫面密集維持這麼久後，才會觸發破裂序列（數字越小，越快開始破裂）。
const burstSequenceDuration = 5; // 破裂序列總長度，越長越慢慢破裂。
let denseHoldTimer = 2; // 畫面密集維持計時器，累積時間到達 denseHoldDuration 後，才會觸發破裂序列。
let burstArmed = false;
let burstSequenceTime = 0; // 破裂序列已經開始後，累積計時用。

let failedSpawnAttempts = 0;
const maxFailedAttempts = 20; // 連續嘗試生成失敗超過這個數量，就停止生成新泡泡。

/*
  彩蛋：故意在畫面上生成「ㄅ級分」六顆泡泡
  （ㄅ／級=ㄐㄧˊ／分=ㄈㄣ，由左至右三欄排列）。

  這六顆泡泡不會被排進全場破裂順序，其他泡泡全部破完後，
  畫面照理說會整個空掉——但這六顆會留下來，彼此輕輕吸引、
  一起緩慢漂浮，同時維持三欄直式注音的相對位置，
  所以最後畫面上會剩下這組還看得出結構的「ㄅ級分」。
*/
const eggBalls = [];
let eggSpawned = false;
// 群體置中基準，讓稍後才冒出來的讚泡泡能對齊同一套座標系統（見 trySpawnThumbsUpBubble）。
let eggGroupAvgDx = 0;
let eggGroupAvgDy = 0;
// 讚的手勢泡泡是否已經冒出來（畫面只剩「ㄅ級分」時才會觸發一次）。
let thumbsUpSpawned = false;

/*
  其他泡泡陸續破裂時，「ㄅ級分」會跟著慢慢變大：
  totalNonEggAtArm 記錄破裂序列開始那一刻還有多少非彩蛋泡泡，
  每一幀用「已經破掉的比例」算出目前的放大倍率 eggGrowthBoost，
  全部破完時（比例=1）放大倍率就到最大 eggMaxGrowthBoost。
*/
let totalNonEggAtArm = 0;
let eggGrowthBoost = 0;
const eggMaxGrowthBoost = 0.5; // 最多放大到 1.5 倍

/*
  等其他泡泡都破完、只剩「ㄅ級分」單獨顯示一段時間後，
  這 6 顆也會破裂、化成彩色墨水（跟其他泡泡一樣送到 GPU 墨水層）。
*/
let eggAloneTimer = 0;
const eggAloneDuration = 5; // 單獨顯示幾秒後自己也破裂
let eggRuptureTriggered = false;

// 想調整「ㄅ級分」泡泡的大小，改這個數字就好
const eggFormationRadius = 140;
const eggToneMarkRadius = eggFormationRadius * 0.55; // 聲調符號本身比較小，泡泡也跟著縮小
// ˊ 要疊在「ㄧ」右邊、稍微偏上，模擬聲調符號標在字母右上角的樣子
const eggToneMarkOffsetX = eggFormationRadius * 0.75;
const eggToneMarkOffsetY = -eggFormationRadius * 0.55;
const eggFormationLayout = [
  { symbol: "ㄅ", col: 0, row: 0, radius: eggFormationRadius },
  { symbol: "ㄐ", col: 1, row: 0, radius: eggFormationRadius },
  { symbol: "ㄧ", col: 1, row: 1, radius: eggFormationRadius },
  {
    symbol: "ˊ", col: 1, row: 1, radius: eggToneMarkRadius,
    offsetX: eggToneMarkOffsetX, offsetY: eggToneMarkOffsetY
  },
  { symbol: "ㄈ", col: 2, row: 0, radius: eggFormationRadius },
  { symbol: "ㄣ", col: 2, row: 1, radius: eggFormationRadius }
];

// 排版用共用間距，「ㄅ級分」本體與稍後才冒出的讚泡泡都靠這兩個值定位，
// 才能維持同一套座標系統。
const eggColSpacing = eggFormationRadius * 4.4;
const eggRowSpacing = eggFormationRadius * 3.1;

// 讚的手勢泡泡：不在初始排版裡，等其他泡泡都破完、只剩「ㄅ級分」時才冒出來
// （見 trySpawnThumbsUpBubble）。col 3 = 分再往右一欄，row 0.5 = ㄈ與ㄣ中間高度。
const thumbsUpSlot = { symbol: "👍", col: 3, row: 0.5, radius: eggFormationRadius };

/*
  「👍」這個 emoji 字元交給系統字型畫，不同作業系統（Windows／macOS／
  Android…）內建的表情符號字型不一樣，畫出來的樣式（立體、扁平、線條風）
  就會不一致。改成直接畫一張固定的圖（Microsoft Fluent Emoji 3D 版本），
  不管在哪台電腦上都長一樣。
*/
const thumbsUpImage = new Image();
thumbsUpImage.src = "./assets/thumbs-up-3d.png";
let thumbsUpImageReady = false;
thumbsUpImage.onload = () => { thumbsUpImageReady = true; };

const colors = [
  "#A99BEF", // 霧紫
  "#C7B8F5", // 淡薰衣草
  "#E7B7D4", // 灰粉
  "#F2C7D9", // 淡粉
  "#A9CBE8", // 霧藍
  "#B8DDE0", // 淡青
  "#D4C5E8", // 淡紫灰
  "#E8D6C1"  // 奶茶色
];

/*
  泡泡顏色改用「洗牌牌堆」發放，而不是每次都獨立隨機挑一個。
  獨立隨機在次數不夠多時常常某幾色連續抽中、某幾色很少出現，
  最後這些顏色的墨水流到水缸裡時比例就會不均勻。
  洗牌牌堆保證每連續 8 顆泡泡一定每種顏色各出現一次，
  最終所有顏色送進水缸的墨水量會非常接近平均。
*/
let colorBag = [];
function nextBallColor() {
  if (colorBag.length === 0) {
    colorBag = [...colors];
    for (let i = colorBag.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [colorBag[i], colorBag[j]] = [colorBag[j], colorBag[i]];
    }
  }
  return colorBag.pop();
}

const bopomofo = [
  "ㄅ", "ㄆ", "ㄇ", "ㄈ",
  "ㄉ", "ㄊ", "ㄋ", "ㄌ",
  "ㄍ", "ㄎ", "ㄏ",
  "ㄐ", "ㄑ", "ㄒ",
  "ㄓ", "ㄔ", "ㄕ", "ㄖ",
  "ㄗ", "ㄘ", "ㄙ",
  "ㄧ", "ㄨ", "ㄩ",
  "ㄚ", "ㄛ", "ㄜ", "ㄝ",
  "ㄞ", "ㄟ", "ㄠ", "ㄡ",
  "ㄢ", "ㄣ", "ㄤ", "ㄥ", "ㄦ"
  ,"ˊ", "ˇ", "ˋ", "˙"
];

function random(min, max) {
  return Math.random() * (max - min) + min;
}

function resize() {
  const pixelRatio = Math.min(
    window.devicePixelRatio || 1,
    2
  );

  width = window.innerWidth;
  height = window.innerHeight;

  canvas.width = width * pixelRatio;
  canvas.height = height * pixelRatio;

  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;

  ctx.setTransform(
    pixelRatio,
    0,
    0,
    pixelRatio,
    0,
    0
  );

  for (const ball of balls) {
    const edgeRadius = ball.radius * plushBulge;
    ball.x = Math.max(
      edgeRadius,
      Math.min(width - edgeRadius, ball.x)
    );

    ball.y = Math.max(
      edgeRadius,
      Math.min(height - edgeRadius, ball.y)
    );
  }
}

window.addEventListener("resize", resize);
resize();

class Ball {
  constructor(x, y, targetRadius) {
    this.x = x;
    this.y = y;

    // 出生時很小
    this.radius = 1;

    // 每顆球的固定最終尺寸
    this.targetRadius = targetRadius;

    // 以時間曲線控制成長：前段快速、接近完成時自然減速。
    this.growthAge = 0;
    this.growthDuration = random(0.48, 0.92);

    // 沒有重力，只有緩慢漂浮
    this.vx = random(-0.8, 0.8);
    this.vy = random(-0.8, 0.8);
    this.floatPhase = random(0, Math.PI * 2);
    this.floatFrequency = random(0.55, 0.95); 

    this.color = nextBallColor();
    // 每顆泡泡在原本顏色上加一點隨機色相偏移，讓每顆都稍微不一樣，
    // 不會整批看起來一模一樣（送到墨水層的顏色還是用原本的 this.color）。
    this.displayColor = jitterHue(this.color, random(-16, 16));

    // 一顆泡泡可以同時被多顆泡泡擠壓
    this.contacts = [];

    this.pressure = 0;
    this.stress = 0;
    this.ruptureThreshold = random(1.0, 1.45);
    this.ruptured = false;
    this.ruptureAge = 0;
    this.inkSent = false;
    this.ruptureAt = Infinity;

    // 「ㄅ級分」彩蛋泡泡：不會被排進破裂序列，會用 eggOffsetX/Y 維持隊形
    this.isEasterEgg = false;
    this.eggOffsetX = 0;
    this.eggOffsetY = 0;

    // 每顆泡泡的柔軟度稍微不同
    this.softness = random(0.9, 1.12);

    // 每顆泡泡隨機選一個注音
    this.symbol =
      bopomofo[
        Math.floor(
          Math.random() *
          bopomofo.length
        )
      ];

    this.rotation =
      random(
        -0.12,
        0.12
      );
  }

  addContact(angle, amount, flatDistance) {
    this.contacts.push({
      angle,
      amount: Math.min(
        amount * this.softness,
        0.34
      ),
      flatDistance
    });
  }

  update(deltaTime) {
  if (this.ruptured) {
    this.ruptureAge += deltaTime;
    if (!this.inkSent && this.ruptureAge > 0.075) this.sendInk();
    return;
  }
  // 「ㄅ級分」核心六顆一開始就直接是滿版大小（維持原本效果）；
  // 其餘泡泡（含稍後才冒出的讚的手勢泡泡）都走由小變大的成長動畫。
  const finalRadius = this.isEasterEgg
    ? this.targetRadius * (1 + eggGrowthBoost)
    : this.targetRadius;

  if (this.isEasterEgg && !this.growFromSmall) {
    this.radius = finalRadius;
  } else if (this.growthAge < this.growthDuration) {
    // Ease-out quart：快速膨脹後逐漸減速，抵達尺寸時速度自然歸零。
    this.growthAge = Math.min(
      this.growthDuration,
      this.growthAge + deltaTime
    );

    const progress = this.growthAge / this.growthDuration;
    const eased = 1 - Math.pow(1 - progress, 4);
    this.radius = 1 + (finalRadius - 1) * eased;
  } else {
    this.radius = finalRadius;
  }

  /*
    使用共享的緩慢水流場。
    鄰近泡泡會往相似方向漂，因此黏住後會整群移動，
    碰撞約束仍會把它們維持在一起。

    想調整飄動幅度就改這幾個振幅數字。
  */
  const time = performance.now() * 0.001;
  const sharedX = Math.sin(time * 0.38 + this.y * 0.0042) * 9.2;
  const sharedY = Math.cos(time * 0.31 + this.x * 0.0035) * 7.6 - 0.76;
  const personalX = Math.sin(time * this.floatFrequency + this.floatPhase) * 1.6;
  const personalY = Math.cos(time * this.floatFrequency * 0.73 + this.floatPhase) * 1.15;

  // 「ㄅ級分」漂浮幅度加大，讓這組彩蛋泡泡在畫面上飄動得更明顯。
  const floatAmplitude = this.isEasterEgg ? 2.6 : 1;

  this.x += (sharedX + personalX) * floatAmplitude * deltaTime;
  this.y += (sharedY + personalY) * floatAmplitude * deltaTime;

  // 接觸左側
  if (this.x - this.radius < 0) {
    this.x = this.radius;

    this.addContact(
      Math.PI,
      0.07
    );
  }

  // 接觸右側
  if (this.x + this.radius > width) {
    this.x = width - this.radius;

    this.addContact(
      0,
      0.07
    );
  }

  // 接觸上方
  if (this.y - this.radius < 0) {
    this.y = this.radius;

    this.addContact(
      -Math.PI / 2,
      0.07
    );
  }

  // 接觸下方
  if (this.y + this.radius > height) {
    this.y = height - this.radius;

    this.addContact(
      Math.PI / 2,
      0.07
    );
  }
}

  updateStress(deltaTime) {
    if (this.ruptured) return;
    this.pressure = this.contacts.reduce((sum, contact) => sum + contact.amount, 0);

    // 彩蛋泡泡永遠不會破裂，也不需要累積破裂警告的裂痕效果。
    if (this.isEasterEgg) {
      this.stress = Math.max(0, this.stress - deltaTime * 0.7);
      return;
    }

    // 畫面尚未達到整體高密度時，只記錄壓力，不累積破裂值。
    if (!burstArmed) {
      this.stress = Math.max(0, this.stress - deltaTime * 0.7);
      return;
    }

    // 解鎖後依照全場排程破裂。鄰居先消失也不會取消，確保最後全部化成墨。
    const warningStart = this.ruptureAt - 1.25;
    this.stress = this.ruptureThreshold * Math.max(
      0,
      Math.min(1, (burstSequenceTime - warningStart) / 1.25)
    );

    if (burstSequenceTime >= this.ruptureAt) this.rupture();
  }

  rupture() {
    if (this.ruptured) return;
    this.ruptured = true;
    this.ruptureAge = 0;
  }

  sendInk() {
    if (this.inkSent) return;
    this.inkSent = true;
    inkFrame.contentWindow?.postMessage({
      type: "bopomofo-burst",
      x: this.x / width,
      y: this.y / height,
      color: this.color,
      radius: this.radius / Math.min(width, height),
      pressure: Math.min(1.5, this.pressure)
    }, "*");
  }

  draw() {
    if (this.ruptured && this.ruptureAge > 0.24) return;
    ctx.save();
    ctx.translate(this.x, this.y);

    if (!this.ruptured) {
      const warning = Math.min(1, this.stress / this.ruptureThreshold);
      const pulse = 1 + warning * 0.026 * Math.sin(performance.now() * 0.042);
      ctx.scale(pulse, pulse);
    } else {
      const t = Math.min(1, this.ruptureAge / 0.24);
      ctx.globalAlpha = Math.pow(1 - t, 1.8);
      ctx.scale(1 + t * 0.34, 1 + t * 0.25);
    }

    const gradient =
      ctx.createRadialGradient(
        -this.radius * 0.25,
        -this.radius * 0.3,
        this.radius * 0.04,
        0,
        0,
        this.radius
      );

    /*
      半透明肥皂膜：中心透光、邊緣顏色較濃，整體看得到自己的顏色。
      這裡不做很亮的高光了——真正的鏡面反光交給下面
      獨立的高光光點來畫，這裡只負責整體的柔和打底。
    */
    gradient.addColorStop(0, "rgba(255,255,255,0.3)");
    gradient.addColorStop(0.12, "rgba(255,255,255,0.12)");
    gradient.addColorStop(0.30, hexToRgba(this.displayColor, 0.4));
    gradient.addColorStop(0.72, hexToRgba(this.displayColor, 0.3));
    gradient.addColorStop(1, hexToRgba(this.displayColor, 0.62));

    /*
      使用大量控制點建立泡泡輪廓。

      每個接觸點都只會影響附近的輪廓，
      所以一顆泡泡可以同時被多顆泡泡擠壓。

      控制點數量依半徑縮放：小泡泡輪廓細節本來就不明顯，
      畫面滿版時小泡泡數量又最多，沒必要花一樣多的運算。
    */
    const pointCount = Math.max(24, Math.min(64, Math.round(this.radius * 0.5)));
    const points = [];

    for (
      let i = 0;
      i < pointCount;
      i++
    ) {
      const angle =
        i / pointCount *
        Math.PI * 2;

      let scale = plushBulge;

      /*
        每個接觸面都是一道「牆」：
        面向接觸方向的那一側，半徑不能超過牆的位置。

        直接取所有牆和圓形本身半徑的最小值，
        等同於把圓形拿去和每一片牆的半平面做交集，
        結果自然就是像肥皂泡泡群那樣、邊界平直的多邊形，
        不會因為多個接觸面疊加而產生波浪紋，
        也不會有牆的影響範圍蓋過整顆泡泡的問題。
      */
      for (const contact of this.contacts) {
        const difference = Math.atan2(
          Math.sin(
            angle - contact.angle
          ),
          Math.cos(
            angle - contact.angle
          )
        );

        const cosDifference = Math.cos(difference);

        // 背向這片牆的角度不受影響（cos<=0 代表牆在背後）
        if (cosDifference <= 0.05) continue;

        const flatRadius =
          contact.flatDistance /
          cosDifference;

        const flatScale =
          flatRadius / this.radius;

        scale = Math.min(scale, flatScale);
      }

      // 避免被壓得過薄或反轉
      scale = Math.max(
        0.55,
        scale
      );

      points.push({
        x:
          Math.cos(angle) *
          this.radius *
          scale,

        y:
          Math.sin(angle) *
          this.radius *
          scale
      });
    }

    /*
      使用 quadraticCurveTo 將控制點
      連接成平滑的柔軟輪廓。
    */
    ctx.beginPath();

    const first = points[0];

    const last =
      points[points.length - 1];

    ctx.moveTo(
      (last.x + first.x) / 2,
      (last.y + first.y) / 2
    );

    for (
      let i = 0;
      i < points.length;
      i++
    ) {
      const current = points[i];

      const next =
        points[
          (i + 1) % points.length
        ];

      ctx.quadraticCurveTo(
        current.x,
        current.y,
        (
          current.x +
          next.x
        ) / 2,
        (
          current.y +
          next.y
        ) / 2
      );
    }

    ctx.closePath();

    ctx.fillStyle = gradient;
    ctx.fill();

    /*
      肥皂膜本身會因為薄膜厚度不同，反射出淡淡的彩虹油光，
      而不是單一顏色。這裡疊一層緩慢旋轉的彩虹漸層，
      用 soft-light 混合模式輕輕蓋在泡泡內部，
      讓裡面多一點顏色變化，同時保持柔和、不搶過泡泡本身的顏色。

      沿用同一條擠壓過的輪廓路徑，所以彩虹只會蓋在泡泡形狀內。

      小泡泡上這層彩虹幾乎看不出來，卻要建立一次 conic gradient
      （這是所有漸層類型中最耗運算的一種），畫面上泡泡一多、
      特別是 OBS 錄製同時佔用 GPU 時就容易卡頓，所以半徑太小就跳過。
    */
    if (!this.ruptured && this.radius > 40) {
      const swirlAngle =
        this.rotation +
        performance.now() * 0.00015;

      const swirl = ctx.createConicGradient(
        swirlAngle,
        -this.radius * 0.1,
        -this.radius * 0.15
      );

      swirl.addColorStop(0, "rgba(255,182,222,0.28)");
      swirl.addColorStop(0.18, "rgba(182,206,255,0.24)");
      swirl.addColorStop(0.38, "rgba(164,255,232,0.22)");
      swirl.addColorStop(0.58, "rgba(255,238,168,0.22)");
      swirl.addColorStop(0.78, "rgba(255,176,214,0.24)");
      swirl.addColorStop(1, "rgba(255,182,222,0.28)");

      ctx.save();
      ctx.globalCompositeOperation = "soft-light";
      ctx.fillStyle = swirl;
      ctx.fill();
      ctx.restore();
    }

    // 虹彩薄膜亮邊，沿用同一條受擠壓輪廓。
    const rimGradient = ctx.createLinearGradient(
      -this.radius,
      -this.radius,
      this.radius,
      this.radius
    );
    rimGradient.addColorStop(0, "rgba(126,238,255,0.62)");
    rimGradient.addColorStop(0.32, "rgba(255,255,255,0.52)");
    rimGradient.addColorStop(0.62, "rgba(255,126,224,0.48)");
    rimGradient.addColorStop(1, hexToRgba(this.displayColor, 0.56));
    ctx.strokeStyle = rimGradient;
    ctx.lineWidth = Math.max(1, this.radius * 0.032);
    ctx.stroke();

    /*
      真實肥皂泡泡的高光不是一大片柔光，而是一兩點
      很小、很清楚的鏡面反光（環境光源在薄膜上的反射）。

      主高光：小、亮、邊緣清楚，稍微拉長模擬鏡面反射的形狀。
      次高光：更小、更淡、放在另一側，模擬薄膜內外兩層反射。
    */
    if (!this.ruptured) {
      const mainHighlightX = -this.radius * 0.34;
      const mainHighlightY = -this.radius * 0.4;
      const mainHighlightR = this.radius * 0.16;

      /*
        先做 translate/rotate/scale，再用「已經在原點」的座標
        建立漸層——漸層座標是用「填色當下」的座標系統計算的，
        如果在變形前就用世界座標建立漸層，填色時會被那組
        變形再套用一次，高光的位置就會跑掉。
      */
      ctx.save();
      ctx.translate(mainHighlightX, mainHighlightY);
      ctx.rotate(-0.5);
      ctx.scale(1, 0.68);

      const mainHighlight = ctx.createRadialGradient(
        0, 0, 0,
        0, 0, mainHighlightR
      );
      mainHighlight.addColorStop(0, "rgba(255,255,255,0.95)");
      mainHighlight.addColorStop(0.45, "rgba(255,255,255,0.5)");
      mainHighlight.addColorStop(1, "rgba(255,255,255,0)");

      ctx.fillStyle = mainHighlight;
      ctx.beginPath();
      ctx.arc(0, 0, mainHighlightR, 0, Math.PI * 2);
      ctx.fill();
      ctx.restore();

      const secondHighlightX = this.radius * 0.38;
      const secondHighlightY = this.radius * 0.46;
      const secondHighlightR = this.radius * 0.07;

      const secondHighlight = ctx.createRadialGradient(
        secondHighlightX, secondHighlightY, 0,
        secondHighlightX, secondHighlightY, secondHighlightR
      );
      secondHighlight.addColorStop(0, "rgba(255,255,255,0.5)");
      secondHighlight.addColorStop(1, "rgba(255,255,255,0)");

      ctx.fillStyle = secondHighlight;
      ctx.beginPath();
      ctx.arc(secondHighlightX, secondHighlightY, secondHighlightR, 0, Math.PI * 2);
      ctx.fill();
    }

    /*
      先保留原本柔軟泡泡外形，
      再把注音放進泡泡內部。
    */
    ctx.save();

    ctx.rotate(this.rotation);

    if (this.symbol === thumbsUpSlot.symbol) {
      // 用固定的圖片畫讚的手勢，避免不同作業系統的 emoji 字型長得不一樣。
      if (thumbsUpImageReady) {
        const size = this.radius * 1.3;
        ctx.globalAlpha = 0.9;
        ctx.drawImage(thumbsUpImage, -size / 2, -size / 2, size, size);
        ctx.globalAlpha = 1;
      }
    } else {
      ctx.font = `
        700
        ${this.radius * 1.15}px
        "Noto Sans TC",
        "Microsoft JhengHei",
        sans-serif
      `;

      ctx.textAlign = "center";
      ctx.textBaseline = "middle";

      ctx.fillStyle =
        "rgba(255, 255, 255, 0.72)";

      ctx.fillText(
        this.symbol,
        0,
        this.radius * 0.04
      );
    }

    ctx.restore();

    // 沒有外框線
    ctx.restore();
  }
}

function armBurstSequence() {
  // 當下受壓越重的泡泡越早破；其餘平均分散在整段演出時間內。
  // 彩蛋泡泡不排進來，維持 ruptureAt = Infinity，永遠不會被排到破裂。
  const waiting = balls
    .filter(ball => !ball.ruptured && !ball.isEasterEgg)
    .map(ball => {
      ball.pressure = ball.contacts.reduce((sum, contact) => sum + contact.amount, 0);
      return ball;
    })
    .sort((a, b) => b.pressure - a.pressure);

  const lastIndex = Math.max(1, waiting.length - 1);
  waiting.forEach((ball, index) => {
    const progress = index / lastIndex;
    const wave = Math.sin(ball.x / Math.max(1, width) * Math.PI) * 0.35;
    ball.ruptureAt = Math.max(
      0.15,
      progress * burstSequenceDuration + wave + random(-0.2, 0.28)
    );
  });

  // 記錄這一刻還有多少非彩蛋泡泡，用來算「ㄅ級分」隨破裂進度放大的比例
  totalNonEggAtArm = waiting.length;
}

function darkenColor(hex, amount) {
  const value =
    parseInt(hex.slice(1), 16);

  const r =
    (value >> 16) & 255;

  const g =
    (value >> 8) & 255;

  const b =
    value & 255;

  return `rgb(
    ${Math.round(r * amount)},
    ${Math.round(g * amount)},
    ${Math.round(b * amount)}
  )`;
}

function hexToRgba(hex, alpha) {
  const value = parseInt(hex.slice(1), 16);
  const r = (value >> 16) & 255;
  const g = (value >> 8) & 255;
  const b = value & 255;
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

// 把 hex 顏色的色相偏移幾度，回傳新的 hex 顏色（飽和度、亮度不變）
function jitterHue(hex, degrees) {
  const value = parseInt(hex.slice(1), 16);
  const r = ((value >> 16) & 255) / 255;
  const g = ((value >> 8) & 255) / 255;
  const b = (value & 255) / 255;

  const max = Math.max(r, g, b);
  const min = Math.min(r, g, b);
  const lightness = (max + min) / 2;
  const delta = max - min;

  let hue = 0;
  let saturation = 0;

  if (delta > 0.0001) {
    saturation = delta / (1 - Math.abs(2 * lightness - 1));

    if (max === r) hue = ((g - b) / delta) % 6;
    else if (max === g) hue = (b - r) / delta + 2;
    else hue = (r - g) / delta + 4;

    hue *= 60;
    if (hue < 0) hue += 360;
  }

  hue = (hue + degrees + 360) % 360;

  const c = (1 - Math.abs(2 * lightness - 1)) * saturation;
  const x = c * (1 - Math.abs((hue / 60) % 2 - 1));
  const m = lightness - c / 2;

  let rr, gg, bb;
  if (hue < 60) { rr = c; gg = x; bb = 0; }
  else if (hue < 120) { rr = x; gg = c; bb = 0; }
  else if (hue < 180) { rr = 0; gg = c; bb = x; }
  else if (hue < 240) { rr = 0; gg = x; bb = c; }
  else if (hue < 300) { rr = x; gg = 0; bb = c; }
  else { rr = c; gg = 0; bb = x; }

  const toHex = (value) => Math.round((value + m) * 255).toString(16).padStart(2, "0");
  return `#${toHex(rr)}${toHex(gg)}${toHex(bb)}`;
}

// 尋找相對空曠的生成位置
function findSpawnPosition(
  targetRadius
) {
  let bestPosition = null;
  let bestClearance = -Infinity;

  for (
    let attempt = 0;
    attempt < 35;
    attempt++
  ) {
    const x = random(
      targetRadius,
      width - targetRadius
    );

    const y = random(
      targetRadius,
      height - targetRadius
    );

    let clearance = Infinity;

    for (const ball of balls) {
      if (ball.ruptured) continue;
      const distance = Math.hypot(
        x - ball.x,
        y - ball.y
      );

      clearance = Math.min(
        clearance,
        distance - ball.radius
      );
    }

    if (
      clearance >
      bestClearance
    ) {
      bestClearance = clearance;
      bestPosition = { x, y };
    }
  }

  // 沒有足夠空間就暫停本次生成
  if (bestClearance < 0.5) {
    return null;
  }

  return bestPosition;
}

// 計算所有泡泡長到最終尺寸後的預計面積
function getProjectedFillRatio() {
  let totalArea = 0;

  for (const ball of balls) {
    if (ball.ruptured) continue;
    totalArea +=
      Math.PI *
      ball.targetRadius *
      ball.targetRadius;
  }

  return (
    totalArea /
    (width * height)
  );
}

/*
  生成「ㄅ級分」彩蛋泡泡群。

  位置固定算在目前視窗的正中央（width/height 的一半），
  不是隨機找空位——每次重新整理都會在畫面正中央出現，
  跟其他泡泡若剛好疊到，交給既有的碰撞系統自然推開即可。
*/
function trySpawnEggFormation() {
  if (eggSpawned) return;

  const offsets = eggFormationLayout.map(slot => ({
    ...slot,
    dx: slot.col * eggColSpacing + (slot.offsetX || 0),
    dy: slot.row * eggRowSpacing + (slot.offsetY || 0)
  }));

  // 群體中心（六個位置的平均），把它對齊到視窗正中央，
  // 每顆泡泡再記住自己相對於中心的位置，
  // 之後靠這個位移量維持隊形一起漂浮。
  const avgDx = offsets.reduce((sum, o) => sum + o.dx, 0) / offsets.length;
  const avgDy = offsets.reduce((sum, o) => sum + o.dy, 0) / offsets.length;

  // 記住這個中心基準，讓稍後才冒出來的讚泡泡也能算出同一套座標系統下
  // 相對於群體中心的位移量，跟其餘六顆用同一個基準對齊。
  eggGroupAvgDx = avgDx;
  eggGroupAvgDy = avgDy;

  const anchorX = width / 2 - avgDx;
  const anchorY = height / 2 - avgDy;

  for (const offset of offsets) {
    const ball = new Ball(
      anchorX + offset.dx,
      anchorY + offset.dy,
      offset.radius
    );
    ball.symbol = offset.symbol;
    ball.isEasterEgg = true;
    ball.eggOffsetX = offset.dx - avgDx;
    ball.eggOffsetY = offset.dy - avgDy;

    balls.push(ball);
    eggBalls.push(ball);
  }

  eggSpawned = true;
}

/*
  讚的手勢泡泡：等畫面上除了「ㄅ級分」以外的泡泡都破完、
  只剩這組彩蛋單獨顯示時，才在「分」的右邊冒出來。
  用跟其他六顆一樣的座標基準（eggGroupAvgDx/Y）算出相對於
  群體中心的位移量，之後才能跟著 applyEggCohesion 一起維持隊形。
*/
function trySpawnThumbsUpBubble() {
  if (thumbsUpSpawned) return;

  const activeEggBalls = eggBalls.filter(ball => !ball.ruptured);
  if (activeEggBalls.length === 0) return;

  let centerX = 0;
  let centerY = 0;
  for (const ball of activeEggBalls) {
    centerX += ball.x;
    centerY += ball.y;
  }
  centerX /= activeEggBalls.length;
  centerY /= activeEggBalls.length;

  const dx = thumbsUpSlot.col * eggColSpacing;
  const dy = thumbsUpSlot.row * eggRowSpacing;

  const ball = new Ball(
    centerX + (dx - eggGroupAvgDx),
    centerY + (dy - eggGroupAvgDy),
    thumbsUpSlot.radius
  );
  ball.symbol = thumbsUpSlot.symbol;
  ball.isEasterEgg = true;
  ball.eggOffsetX = dx - eggGroupAvgDx;
  ball.eggOffsetY = dy - eggGroupAvgDy;
  // 跟核心六顆不同，讚的手勢泡泡要像一般泡泡一樣由小變大冒出來。
  ball.growFromSmall = true;
  // 這顆是後來才加入的衛星泡泡，只能跟著群體中心走，
  // 不能拿去平均進中心點——不然它偏右的位移量會把中心一起拖著往右跑
  // （中心每幀往它偏移量的方向修正一點，越修正越往右，導致整組不斷右移）。
  ball.excludeFromEggCenter = true;

  balls.push(ball);
  eggBalls.push(ball);

  thumbsUpSpawned = true;
}

// 讓彩蛋泡泡群緩緩靠向彼此，維持隊形一起漂浮
function applyEggCohesion(deltaTime) {
  const activeEggBalls = eggBalls.filter(ball => !ball.ruptured);
  if (activeEggBalls.length < 2) return;

  // 群體中心只由原本的核心成員決定，後來才加入的衛星泡泡（如讚的手勢）
  // 不參與計算，避免它的位移量把中心一起拖走。
  const anchorBalls = activeEggBalls.filter(ball => !ball.excludeFromEggCenter);
  const centerSource = anchorBalls.length > 0 ? anchorBalls : activeEggBalls;

  let centerX = 0;
  let centerY = 0;

  for (const ball of centerSource) {
    centerX += ball.x;
    centerY += ball.y;
  }

  centerX /= centerSource.length;
  centerY /= centerSource.length;

  const pull = Math.min(1, deltaTime * 1.2);

  for (const ball of activeEggBalls) {
    const targetX = centerX + ball.eggOffsetX;
    const targetY = centerY + ball.eggOffsetY;
    ball.x += (targetX - ball.x) * pull;
    ball.y += (targetY - ball.y) * pull;
  }
}

/*
  更新「ㄅ級分」隨破裂進度的放大倍率，以及全場都破完後的
  單獨顯示計時——顯示滿 eggAloneDuration 秒後，這 6 顆也跟著破裂。
*/
function updateEggLifecycle(deltaTime) {
  if (!eggSpawned) return;

  if (burstArmed && totalNonEggAtArm > 0) {
    const nonEggAliveCount = balls.filter(
      ball => !ball.isEasterEgg && !ball.ruptured
    ).length;

    const poppedFraction = Math.max(
      0,
      Math.min(1, 1 - nonEggAliveCount / totalNonEggAtArm)
    );

    eggGrowthBoost = poppedFraction * eggMaxGrowthBoost;

    if (!eggRuptureTriggered) {
      if (nonEggAliveCount === 0) {
        // 畫面上除了「ㄅ級分」以外的泡泡都破完的那一刻，讚的手勢泡泡才冒出來。
        if (!thumbsUpSpawned) trySpawnThumbsUpBubble();

        eggAloneTimer += deltaTime;

        if (eggAloneTimer >= eggAloneDuration) {
          for (const ball of eggBalls) ball.rupture();
          eggRuptureTriggered = true;
        }
      } else {
        eggAloneTimer = 0;
      }
    }
  }
}

function spawnBall() {
  if (stopped) return;

  const fillRatio =
    getProjectedFillRatio();

  /*
    畫面達到一定密度後，
    永久停止生成新泡泡。
  */
  if (fillRatio >= stopFillRatio) {
    stopped = true;

    console.log(
      "畫面密度已達標，停止生成泡泡。",
      fillRatio
    );

    return;
  }

  /*
    ==========================================
    泡泡大小在這裡調整！
    每個階段是 random(最小半徑, 最大半徑)，單位是 px。
    畫面越滿（fillRatio 越高），後面生成的泡泡會刻意變小，
    這樣才能繼續往空隙裡塞，不會太早停止生成。
    ==========================================
  */
 let targetRadius;

if (fillRatio < 0.72) {
  targetRadius = random(95, 265); // 前段：畫面還空曠時生成的大泡泡
} else if (fillRatio < 1.05) {
  targetRadius = random(54, 156); // 中段：畫面漸滿，改生成中型泡泡
} else {
  targetRadius = random(24, 82); // 後段：畫面快滿，只塞得下小泡泡
}

  const position =
    findSpawnPosition(
      targetRadius
    );

  if (!position) {
    failedSpawnAttempts++;

    if (
      failedSpawnAttempts >=
      maxFailedAttempts
    ) {
      stopped = true;

      console.log(
        "畫面已滿，停止生成泡泡。"
      );
    }

    return;
  }

  balls.push(
    new Ball(
      position.x,
      position.y,
      targetRadius
    )
  );

  failedSpawnAttempts = 0;
}

function solveCollisions() {
  /*
    這裡不再模擬彈跳碰撞。

    兩顆泡泡靠近後，會緩慢移向固定的
    接觸距離，形成黏在一起的效果。
  */
  for (
    let iteration = 0;
    iteration < 5;
    iteration++
  ) {
    for (
      let i = 0;
      i < balls.length;
      i++
    ) {
      for (
        let j = i + 1;
        j < balls.length;
        j++
      ) {
        const a = balls[i];
        const b = balls[j];
        if (a.ruptured || b.ruptured) continue;

        let dx = b.x - a.x;
        let dy = b.y - a.y;

        let distance = Math.hypot(
          dx,
          dy
        );

        if (distance === 0) {
          const randomAngle =
            random(
              0,
              Math.PI * 2
            );

          dx = Math.cos(randomAngle);
          dy = Math.sin(randomAngle);
          distance = 1;
        }

        const minimumDistance =
          a.radius + b.radius;

        const overlap =
          minimumDistance -
          distance;

        /*
          還差7px就視為已經碰到。

          這會讓泡泡在接近時主動吸附，
          不需要真的撞進彼此才產生反應。
        */
        if (overlap > -7) {
          const nx = dx / distance;
          const ny = dy / distance;

          /*
            允許約10%的柔軟壓縮，
            讓兩顆泡泡形成貼合面。
          */
          const allowedCompression =
            Math.min(
              a.radius,
              b.radius
            ) * 0.14;

          const targetDistance =
            minimumDistance -
            allowedCompression;

          const distanceError =
            distance -
            targetDistance;

          /*
            每幀只修正一小部分距離。

            因此泡泡會慢慢黏合，
            而不是突然互相推開。
          */
          const correction =
            distanceError * 0.065;

          a.x +=
            nx *
            correction *
            0.5;

          a.y +=
            ny *
            correction *
            0.5;

          b.x -=
            nx *
            correction *
            0.5;

          b.y -=
            ny *
            correction *
            0.5;

          // 不加入任何反彈速度
          a.vx = 0;
          a.vy = 0;
          b.vx = 0;
          b.vy = 0;

          /*
            接觸方向只在第一次迴圈記錄，
            避免同一個凹痕被重複疊加。
          */
          if (iteration === 0) {
            const pressure =
              Math.min(
                0.17,
                Math.max(
                  0.055,
                  overlap /
                  Math.max(
                    1,
                    Math.min(
                      a.radius,
                      b.radius
                    )
                  ) *
                  0.34
                )
              );

            const contactAngle =
              Math.atan2(
                ny,
                nx
              );

            /*
              接觸面拉直成一條直線，而不是兩顆泡泡
              各自維持圓弧、互相交疊出雙重弧線。

              flatDistance 是「泡泡中心到貼合面」的距離，
              兩顆泡泡的 flatDistance 相加剛好等於 targetDistance
              （兩球穩定貼合時該有的中心距離），所以兩邊拉出來的
              線會重合成同一條，而不是各自獨立的圓弧。

              這裡刻意用 targetDistance 而不是上面算好的 distance：
              distance 在兩顆泡泡幾乎重疊（distance === 0）時，
              前面會被硬改成 1 這個假值，只是為了避免除以零，
              並不是真正的物理距離。如果拿它來算 flatDistance，
              會讓貼合面幾乎貼在泡泡中心，導致泡泡被整片削掉一半。
              targetDistance 只由兩顆泡泡的半徑決定，不會有這個問題。
            */
            const flatDistanceA =
              targetDistance *
              (a.radius / (a.radius + b.radius));

            const flatDistanceB =
              targetDistance *
              (b.radius / (a.radius + b.radius));

            a.addContact(
              contactAngle,
              pressure,
              flatDistanceA
            );

            b.addContact(
              contactAngle +
              Math.PI,
              pressure,
              flatDistanceB
            );
          }
        }
      }
    }
  }
}

function keepBallsInsideScreen() {
  for (const ball of balls) {
    if (ball.ruptured) continue;
    const edgeRadius = ball.radius * plushBulge;
    ball.x = Math.max(
      edgeRadius,
      Math.min(
        width - edgeRadius,
        ball.x
      )
    );

    ball.y = Math.max(
      edgeRadius,
      Math.min(
        height - edgeRadius,
        ball.y
      )
    );
  }
}

function drawBackground() {
  ctx.clearRect(0, 0, width, height);
}

function animate(currentTime) {
  const deltaTime = Math.min(
    (
      currentTime -
      lastTime
    ) / 1000,
    0.033
  );

  lastTime = currentTime;
  spawnTimer += deltaTime;

  // 持續生成，直到密度達到設定值（生成速度看上面的 spawnInterval）
  if (
    !stopped &&
    spawnTimer >= spawnInterval
  ) {
    spawnBall();
    spawnTimer = 0;
  }

  // 畫面上已經有一些泡泡後，找機會偷偷生成「ㄅ級分」彩蛋泡泡群
  if (!eggSpawned && !stopped && balls.length >= 5) {
    trySpawnEggFormation();
  }

  /*
    每一幀先清除舊接觸點，
    再根據目前碰撞重新計算形狀。
  */
  for (const ball of balls) {
    ball.contacts.length = 0;
    ball.update(deltaTime);
  }

  solveCollisions();
  applyEggCohesion(deltaTime);
  keepBallsInsideScreen();

  /*
    必須同時符合：
    1. 已經停止生成新泡泡。
    2. 預計填充率達到高密度門檻。
    3. 密集畫面維持一段時間。

    因此不會在畫面仍稀疏時提早破裂。
  */
  if (!burstArmed) {
  /*
    只要泡泡已經停止生成，
    就開始計算滿版停留時間。
  */
  if (stopped) {
    denseHoldTimer += deltaTime;

    if (
      denseHoldTimer >=
      denseHoldDuration
    ) {
      burstArmed = true;
      burstSequenceTime = 0;

      // 安排所有泡泡逐顆破裂
      armBurstSequence();
    }
  } else {
    denseHoldTimer = 0;
  }
}

  if (burstArmed) burstSequenceTime += deltaTime;

  updateEggLifecycle(deltaTime);

  for (const ball of balls) ball.updateStress(deltaTime);

  for (let i = balls.length - 1; i >= 0; i--) {
    if (balls[i].ruptured && balls[i].ruptureAge > 0.24) balls.splice(i, 1);
  }

  drawBackground();

  for (const ball of balls) {
    ball.draw();
  }

  requestAnimationFrame(
    animate
  );
}

requestAnimationFrame(animate);
