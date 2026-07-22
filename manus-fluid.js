
(() => {
'use strict';

/* ════════════════════════════════════════════════
   墨流し — GPU流体シミュレーション
   速度場: Stable Fluids (advect → vorticity → project)
   染料場: 吸光度(absorption)として蓄積し、
           表示時に 紙色 × exp(-A) で減法混色する
   ════════════════════════════════════════════════ */

const config = {
  SIM_RES: 256,            // 速度場の解像度
  DYE_RES: 1280,           // 染料場の解像度(長辺)
  PRESSURE_ITER: 28,
  // 速度衰減加快，墨團堆好形狀後流動就儘快靜止，
  // 不會一直被殘留的流場繼續拉扯成捲曲細絲。
  VEL_DISSIPATION: 0.55,
  // 墨場要慢慢淡出，不然幾十顆泡泡的顏色一直疊加在同一塊畫面上，
  // 混久了色相會平均成灰濁的髒色。淡出後舊墨先讓開，新墨色才乾淨。
  DYE_DISSIPATION: 0.05,
  // 降低捲曲擾動，墨團才不會被扯成細絲，維持圓潤堆疊的雲朵感。
  CURL: 1.5,
  SPLAT_RADIUS: 0.0026,
  SPLAT_FORCE: 5200,
};

const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;

/* ── インク定義(表示色 → 吸光ベクトル) ── */
const INKS = {
  sumi:    new THREE.Color('#1a1a1f'),
  ai:      new THREE.Color('#16407a'),
  shu:     new THREE.Color('#c8372d'),
  matsuba: new THREE.Color('#2e6e52'),
};
const INK_KEYS = Object.keys(INKS);
const PAPER = new THREE.Color('#030407');

// 黑底模式直接儲存彩色染料能量；墨量越多越亮，不再因吸光累積而變黑。
function inkAbsorption(c, strength) {
  return new THREE.Vector3(
    c.r * strength * 1.45,
    c.g * strength * 1.45,
    c.b * strength * 1.45
  );
}

/* ── レンダラ ── */
const renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false, depth: false, stencil: false });
renderer.setSize(innerWidth, innerHeight);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
renderer.autoClear = false;
document.body.appendChild(renderer.domElement);

const camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0, 1);
const scene = new THREE.Scene();
const quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), null);
scene.add(quad);

/* ── FBO ── */
function makeRT(w, h) {
  return new THREE.WebGLRenderTarget(w, h, {
    minFilter: THREE.LinearFilter,
    magFilter: THREE.LinearFilter,
    wrapS: THREE.ClampToEdgeWrapping,
    wrapT: THREE.ClampToEdgeWrapping,
    format: THREE.RGBAFormat,
    type: THREE.HalfFloatType,
    depthBuffer: false,
  });
}
function makeDoubleFBO(w, h) {
  return {
    read: makeRT(w, h), write: makeRT(w, h),
    texel: new THREE.Vector2(1 / w, 1 / h),
    swap() { const t = this.read; this.read = this.write; this.write = t; },
    resize(nw, nh) {
      this.read.setSize(nw, nh); this.write.setSize(nw, nh);
      this.texel.set(1 / nw, 1 / nh);
    },
  };
}

function simSizes() {
  const aspect = innerWidth / innerHeight;
  const sim = config.SIM_RES, dye = Math.min(config.DYE_RES, Math.max(innerWidth, innerHeight));
  return aspect >= 1
    ? { sw: Math.round(sim * aspect), sh: sim, dw: dye, dh: Math.round(dye / aspect) }
    : { sw: sim, sh: Math.round(sim / aspect), dw: Math.round(dye * aspect), dh: dye };
}

let S = simSizes();
const velocity   = makeDoubleFBO(S.sw, S.sh);
const dye        = makeDoubleFBO(S.dw, S.dh);
const baselineDye = makeRT(S.dw, S.dh);
let baselineReady = false;
const pressure   = makeDoubleFBO(S.sw, S.sh);
const curlRT     = makeRT(S.sw, S.sh);
const divergeRT  = makeRT(S.sw, S.sh);

/* ── シェーダ ── */
const VERT = /* glsl */`
  varying vec2 vUv;
  void main(){ vUv = uv; gl_Position = vec4(position.xy, 0.0, 1.0); }
`;

function prog(frag, uniforms) {
  return new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: frag, uniforms, depthTest: false, depthWrite: false });
}

const advectMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity, uSource;
  uniform vec2 uTexel;
  uniform float uDt, uDissipation;
  void main(){
    vec2 coord = vUv - uDt * texture2D(uVelocity, vUv).xy * uTexel;
    vec4 result = texture2D(uSource, coord);
    gl_FragColor = result / (1.0 + uDissipation * uDt);
  }
`, {
  uVelocity: { value: null }, uSource: { value: null },
  uTexel: { value: new THREE.Vector2() }, uDt: { value: 0 }, uDissipation: { value: 0 },
});

const splatMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTarget;
  uniform float uAspect, uRadius;
  uniform vec2 uPoint;
  uniform vec3 uColor;
  void main(){
    vec2 p = vUv - uPoint;
    p.x *= uAspect;
    vec3 splat = exp(-dot(p, p) / uRadius) * uColor;
    gl_FragColor = vec4(texture2D(uTarget, vUv).rgb + splat, 1.0);
  }
`, {
  uTarget: { value: null }, uAspect: { value: 1 }, uRadius: { value: 0.001 },
  uPoint: { value: new THREE.Vector2() }, uColor: { value: new THREE.Vector3() },
});

// 墨量有上限的染料材質，避免固定資料源長時間累積成整片純黑
const dyeSplatMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTarget;
  uniform float uAspect, uRadius;
  uniform vec2 uPoint;
  uniform vec3 uColor;
  void main(){
    vec2 p = vUv - uPoint;
    p.x *= uAspect;
    vec3 current = texture2D(uTarget, vUv).rgb;
    vec3 incoming = exp(-dot(p, p) / uRadius) * uColor;
    float oldPeak = max(current.r, max(current.g, current.b));
    float newPeak = max(incoming.r, max(incoming.g, incoming.b));

    vec3 oldHue = oldPeak > 0.0001 ? current / oldPeak : vec3(0.0);
    vec3 newHue = newPeak > 0.0001 ? incoming / newPeak : oldHue;
    // 新墨要蓋掉舊墨色相多一點，不然顏色一直折衷混合、越疊越灰濁。
    float hueMix = clamp(newPeak / (oldPeak + newPeak + 0.0001) * 0.95, 0.0, 0.92);
    vec3 mixedHue = mix(oldHue, newHue, hueMix);
    float mixedAmount = min(1.7, oldPeak + newPeak * 0.32);

    // 保存局部主色，不把所有 RGB 直接加成白色。
    gl_FragColor = vec4(mixedHue * mixedAmount, 1.0);
  }
`, {
  uTarget: { value: null }, uAspect: { value: 1 }, uRadius: { value: 0.001 },
  uPoint: { value: new THREE.Vector2() }, uColor: { value: new THREE.Vector3() },
});

// 清水遮罩：移除選取區中心的墨，不新增白色顏料
const clearDyeMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTarget;
  uniform float uAspect, uRadius, uAmount;
  uniform vec2 uPoint;
  void main(){
    vec2 p = vUv - uPoint;
    p.x *= uAspect;
    float mask = clamp(exp(-dot(p, p) / uRadius) * uAmount, 0.0, 1.0);
    gl_FragColor = vec4(texture2D(uTarget, vUv).rgb * (1.0 - mask), 1.0);
  }
`, {
  uTarget: { value: null }, uAspect: { value: 1 }, uRadius: { value: 0.01 },
  uPoint: { value: new THREE.Vector2() }, uAmount: { value: 1 },
});

const curlMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture2D(uVelocity, vUv - vec2(uTexel.x, 0.0)).y;
    float R = texture2D(uVelocity, vUv + vec2(uTexel.x, 0.0)).y;
    float B = texture2D(uVelocity, vUv - vec2(0.0, uTexel.y)).x;
    float T = texture2D(uVelocity, vUv + vec2(0.0, uTexel.y)).x;
    gl_FragColor = vec4(0.5 * (R - L - T + B), 0.0, 0.0, 1.0);
  }
`, { uVelocity: { value: null }, uTexel: { value: new THREE.Vector2() } });

const vorticityMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity, uCurl;
  uniform vec2 uTexel;
  uniform float uCurlStrength, uDt;
  void main(){
    float L = texture2D(uCurl, vUv - vec2(uTexel.x, 0.0)).x;
    float R = texture2D(uCurl, vUv + vec2(uTexel.x, 0.0)).x;
    float B = texture2D(uCurl, vUv - vec2(0.0, uTexel.y)).x;
    float T = texture2D(uCurl, vUv + vec2(0.0, uTexel.y)).x;
    float C = texture2D(uCurl, vUv).x;
    vec2 force = 0.5 * vec2(abs(T) - abs(B), abs(R) - abs(L));
    force /= length(force) + 0.0001;
    force *= uCurlStrength * C;
    force.y *= -1.0;
    vec2 vel = texture2D(uVelocity, vUv).xy + force * uDt;
    gl_FragColor = vec4(clamp(vel, -1000.0, 1000.0), 0.0, 1.0);
  }
`, {
  uVelocity: { value: null }, uCurl: { value: null },
  uTexel: { value: new THREE.Vector2() }, uCurlStrength: { value: 0 }, uDt: { value: 0 },
});

const divergeMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture2D(uVelocity, vUv - vec2(uTexel.x, 0.0)).x;
    float R = texture2D(uVelocity, vUv + vec2(uTexel.x, 0.0)).x;
    float B = texture2D(uVelocity, vUv - vec2(0.0, uTexel.y)).y;
    float T = texture2D(uVelocity, vUv + vec2(0.0, uTexel.y)).y;
    vec2 C = texture2D(uVelocity, vUv).xy;
    if (vUv.x - uTexel.x < 0.0) L = -C.x;
    if (vUv.x + uTexel.x > 1.0) R = -C.x;
    if (vUv.y - uTexel.y < 0.0) B = -C.y;
    if (vUv.y + uTexel.y > 1.0) T = -C.y;
    gl_FragColor = vec4(0.5 * (R - L + T - B), 0.0, 0.0, 1.0);
  }
`, { uVelocity: { value: null }, uTexel: { value: new THREE.Vector2() } });

const pressureMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uPressure, uDivergence;
  uniform vec2 uTexel;
  void main(){
    float L = texture2D(uPressure, vUv - vec2(uTexel.x, 0.0)).x;
    float R = texture2D(uPressure, vUv + vec2(uTexel.x, 0.0)).x;
    float B = texture2D(uPressure, vUv - vec2(0.0, uTexel.y)).x;
    float T = texture2D(uPressure, vUv + vec2(0.0, uTexel.y)).x;
    float div = texture2D(uDivergence, vUv).x;
    gl_FragColor = vec4((L + R + B + T - div) * 0.25, 0.0, 0.0, 1.0);
  }
`, { uPressure: { value: null }, uDivergence: { value: null }, uTexel: { value: new THREE.Vector2() } });

const gradientMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uPressure, uVelocity;
  uniform vec2 uTexel;
  void main(){
    float L = texture2D(uPressure, vUv - vec2(uTexel.x, 0.0)).x;
    float R = texture2D(uPressure, vUv + vec2(uTexel.x, 0.0)).x;
    float B = texture2D(uPressure, vUv - vec2(0.0, uTexel.y)).x;
    float T = texture2D(uPressure, vUv + vec2(0.0, uTexel.y)).x;
    vec2 vel = texture2D(uVelocity, vUv).xy - vec2(R - L, T - B);
    gl_FragColor = vec4(vel, 0.0, 1.0);
  }
`, { uPressure: { value: null }, uVelocity: { value: null }, uTexel: { value: new THREE.Vector2() } });

const clearMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uTexture;
  uniform float uValue;
  void main(){ gl_FragColor = uValue * texture2D(uTexture, vUv); }
`, { uTexture: { value: null }, uValue: { value: 0.8 } });

const restoreMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uCurrent, uBaseline;
  uniform float uDt, uSpeed;
  void main(){
    vec3 current = texture2D(uCurrent, vUv).rgb;
    vec3 baseline = texture2D(uBaseline, vUv).rgb;
    float amount = 1.0 - exp(-uSpeed * uDt);
    gl_FragColor = vec4(mix(current, baseline, amount), 1.0);
  }
`, {
  uCurrent: { value:null }, uBaseline: { value:null },
  uDt: { value:0 }, uSpeed: { value:1.65 },
});

/* ── 表示: 和紙テクスチャ + 減法混色 ── */
const displayMat = prog(/* glsl */`
  precision highp float;
  varying vec2 vUv;
  uniform sampler2D uDye;
  uniform vec2 uTexel;
  uniform vec3 uPaper;
  uniform float uTime;

  float hash(vec2 p){ return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453); }
  float noise(vec2 p){
    vec2 i=floor(p), f=fract(p);
    f=f*f*(3.0-2.0*f);
    return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),
               mix(hash(i+vec2(0,1)),hash(i+vec2(1,1)),f.x),f.y);
  }

  // 把墨量轉成一個 0~1 的「厚度」高度場，之後用鄰近高度差算出假法向量來打光，
  // 讓螢幕看起來像有厚度的水缸、墨水本身是有立體明暗的，而不是一片平面色塊。
  float inkHeight(vec2 uv){
    vec3 d = texture2D(uDye, uv).rgb;
    float peak = max(d.r, max(d.g, d.b));
    return 1.0 - exp(-peak * 1.7);
  }

  void main(){
    // 和紙の繊維ノイズ
    float fiber = noise(vUv * 420.0) * 0.028
                + noise(vUv * 180.0) * 0.022
                + noise(vUv * 60.0)  * 0.018;

    // 染料場轉成顏色。濃度越高越往白色混，模擬濃稠、不透光的粉彩墨霧，
    // 而不是黑底上的霓虹發光線條。
    vec3 dye = texture2D(uDye, vUv).rgb;
    float dyePeak = max(dye.r, max(dye.g, dye.b));
    float dyeFloor = min(dye.r, min(dye.g, dye.b));
    float dyeChroma = max(0.0, dyePeak - dyeFloor);
    vec3 dyeHue = dyeChroma > 0.0001 ? (dye - vec3(dyeFloor)) / dyeChroma : vec3(0.0);
    float intensity = (1.0 - exp(-dyePeak * 2.4)) * 0.98;
    // 先正規化色相再計算亮度，墨量增加不會把 RGB 三色一起推成白色。
    float saturationGuard = smoothstep(0.025, 0.22, dyeChroma / max(dyePeak, 0.0001));
    // 指數調低讓色相更快到滿彩度，彩度看起來更足。
    vec3 satColor = pow(clamp(dyeHue, 0.0, 1.0), vec3(0.55)) * saturationGuard;
    // 白色混合比例降低、起點延後——只有真的很濃的核心才明顯偏白，
    // 大部分區域保留鮮明色彩，不會整片被沖淡。
    float pastelMix = smoothstep(0.15, 0.75, intensity) * 0.42;
    vec3 core = mix(satColor, vec3(1.0), pastelMix) * intensity;

    // 周圍取樣形成柔和光暈，使捲曲墨緣更立體、顏色更豐富。
    vec2 glowStep = uTexel * 5.0;
    vec3 nearby = (
      texture2D(uDye, vUv + vec2(glowStep.x, 0.0)).rgb +
      texture2D(uDye, vUv - vec2(glowStep.x, 0.0)).rgb +
      texture2D(uDye, vUv + vec2(0.0, glowStep.y)).rgb +
      texture2D(uDye, vUv - vec2(0.0, glowStep.y)).rgb
    ) * 0.25;
    float nearbyPeak = max(nearby.r, max(nearby.g, nearby.b));
    vec3 nearbyHue = nearbyPeak > 0.0001 ? nearby / nearbyPeak : vec3(0.0);
    vec3 glow = pow(clamp(nearbyHue, 0.0, 1.0), vec3(0.9))
      * (1.0 - exp(-nearbyPeak * 0.9));

    float presence = clamp(max(core.r, max(core.g, core.b)), 0.0, 1.0);

    /*
      立體明暗：像積雲那樣，凹陷處（雲塊跟雲塊交界的縫隙）變暗、
      凸起處（每一團雲塊的頂部）變亮，做出蓬鬆堆疊的體積遮蔽感，
      而不是單純方向光那種光滑漸層。
    */
    float hC = inkHeight(vUv);

    // 細緻皺褶（小尺度表面起伏）
    vec2 bumpStep = uTexel * 5.0;
    float hL = inkHeight(vUv - vec2(bumpStep.x, 0.0));
    float hR = inkHeight(vUv + vec2(bumpStep.x, 0.0));
    float hB = inkHeight(vUv - vec2(0.0, bumpStep.y));
    float hT = inkHeight(vUv + vec2(0.0, bumpStep.y));
    float gx = (hR - hL) * 3.0;
    float gy = (hT - hB) * 3.0;
    // 用中心與四周鄰居的高度差算「凹凸曲率」：中心比周圍高＝凸起／
    // 比周圍低＝凹陷，這就是雲朵堆疊時縫隙變暗、頂部變亮的關鍵。
    float curvature = hC * 4.0 - (hL + hR + hT + hB);

    // 大尺度渾圓感（整片雲塊本身的堆疊弧度），這是主要的體積感來源
    vec2 bumpStep2 = uTexel * 26.0;
    float hL2 = inkHeight(vUv - vec2(bumpStep2.x, 0.0));
    float hR2 = inkHeight(vUv + vec2(bumpStep2.x, 0.0));
    float hB2 = inkHeight(vUv - vec2(0.0, bumpStep2.y));
    float hT2 = inkHeight(vUv + vec2(0.0, bumpStep2.y));
    gx += (hR2 - hL2) * 3.0;
    gy += (hT2 - hB2) * 3.0;
    float curvature2 = hC * 4.0 - (hL2 + hR2 + hT2 + hB2);

    vec3 normal = normalize(vec3(-gx, -gy, 1.0));

    vec3 lightDir = normalize(vec3(-0.35, 0.6, 0.82));
    vec3 halfDir = normalize(lightDir + vec3(0.0, 0.0, 1.0));

    float diffuse = dot(normal, lightDir) * 0.5 + 0.5;
    float spec = pow(max(dot(normal, halfDir), 0.0), 5.0);

    // 遮蔽感：凹陷處大幅壓暗、凸起處適度提亮，模擬雲朵堆疊的厚實感
    float occlusion = clamp(curvature * 2.6 + curvature2 * 1.8, -1.0, 1.0);
    float shade = clamp(0.62 + diffuse * 0.28 + occlusion * 0.6, 0.18, 1.55);
    vec3 lit = core * shade + vec3(spec) * 0.14 * presence;

    vec3 col = uPaper + lit * 0.92 + glow * 0.05;
    col += fiber * presence * 0.055;

    // 端の暗み(和紙の縁)
    vec2 uv2 = vUv * (1.0 - vUv.yx);
    float vign = pow(uv2.x * uv2.y * 15.0, 0.18);
    col *= 0.88 + 0.12 * vign;

    gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);
  }
`, {
  uDye: { value: null }, uTexel: { value: new THREE.Vector2() },
  uPaper: { value: new THREE.Vector3(PAPER.r, PAPER.g, PAPER.b) },
  uTime: { value: 0 },
});

/* ── blit ── */
function blit(mat, target) {
  quad.material = mat;
  renderer.setRenderTarget(target);
  renderer.render(scene, camera);
}

/* ── スプラット ── */
function splatVelocity(x, y, fx, fy, radiusMul) {
  splatMat.uniforms.uTarget.value = velocity.read.texture;
  splatMat.uniforms.uAspect.value = innerWidth / innerHeight;
  splatMat.uniforms.uPoint.value.set(x, y);
  splatMat.uniforms.uRadius.value = config.SPLAT_RADIUS * (radiusMul || 1);
  splatMat.uniforms.uColor.value.set(fx, fy, 0);
  blit(splatMat, velocity.write);
  velocity.swap();
}
function splatDye(x, y, absorption, radiusMul) {
  dyeSplatMat.uniforms.uTarget.value = dye.read.texture;
  dyeSplatMat.uniforms.uAspect.value = innerWidth / innerHeight;
  dyeSplatMat.uniforms.uPoint.value.set(x, y);
  dyeSplatMat.uniforms.uRadius.value = config.SPLAT_RADIUS * (radiusMul || 1);
  dyeSplatMat.uniforms.uColor.value.copy(absorption);
  blit(dyeSplatMat, dye.write);
  dye.swap();
}
function clearDye(x, y, radiusMul, amount = 1) {
  clearDyeMat.uniforms.uTarget.value = dye.read.texture;
  clearDyeMat.uniforms.uAspect.value = innerWidth / innerHeight;
  clearDyeMat.uniforms.uPoint.value.set(x, y);
  clearDyeMat.uniforms.uRadius.value = config.SPLAT_RADIUS * radiusMul;
  clearDyeMat.uniforms.uAmount.value = amount;
  blit(clearDyeMat, dye.write);
  dye.swap();
}

/* ── 一滴落とす ── */
function dropInk(x, y, color, strength, radiusMul = 1.0) {
  // 墨量直接對應吸光度；原值過低，宣紙上只剩幾乎不可見的灰霧
  const abs = inkAbsorption(color, strength * 0.68);
  splatDye(x, y, abs, radiusMul);
  const angle = Math.random() * Math.PI * 2;
  const speed = 60 + Math.random() * 80;
  splatVelocity(x, y, Math.cos(angle) * speed, Math.sin(angle) * speed, 0.8 + radiusMul * 0.45);
}

/* ── インクモード ── */
let inkMode = 'sumi';
let inkCycleIdx = 0;
function currentInkColor(advance) {
  if (inkMode === 'cycle') {
    const c = INKS[INK_KEYS[inkCycleIdx % INK_KEYS.length]];
    if (advance) inkCycleIdx++;
    return c;
  }
  return INKS[inkMode] || INKS.sumi;
}

/* ── ポインタ ── */
const pointer = {
  down: false, moved: false, inside: false,
  x: 0, y: 0, px: 0, py: 0,
  lastMove: 0, dwellArmed: false,
  color: INKS.sumi
};
let lastInteraction = 0;

function toUV(e) {
  const r = renderer.domElement.getBoundingClientRect();
  return { x: (e.clientX - r.left) / r.width, y: 1 - (e.clientY - r.top) / r.height };
}
const canvas = renderer.domElement;
canvas.addEventListener('pointerdown', e => {
  const p = toUV(e);
  pointer.down = true;
  pointer.inside = true;
  pointer.x = pointer.px = p.x; pointer.y = pointer.py = p.y;
  pointer.color = INKS.sumi;
  pointer.lastMove = performance.now();
  pointer.dwellArmed = true;
  lastInteraction = performance.now();
  hideHint();
});
canvas.addEventListener('pointermove', e => {
  const p = toUV(e);
  pointer.px = pointer.x; pointer.py = pointer.y;
  pointer.x = p.x; pointer.y = p.y;
  pointer.moved = true;
  pointer.inside = true;
  pointer.lastMove = performance.now();
  pointer.dwellArmed = true;
  activeClear = null;
  lastInteraction = performance.now();
  const strength = Math.min(1, Math.hypot(pointer.x - pointer.px, pointer.y - pointer.py) * 35);
  parent.postMessage({ type: 'ink-motion', x: pointer.x, y: 1 - pointer.y, strength }, '*');
  try { parent.dispatchEvent(new parent.CustomEvent('inkmotion', { detail: { strength } })); } catch {}
});
addEventListener('pointerup', () => { pointer.down = false; });
addEventListener('pointercancel', () => { pointer.down = false; });
canvas.addEventListener('pointerleave', () => { pointer.inside = false; pointer.dwellArmed = false; parent.postMessage({ type: 'ink-leave' }, '*'); });

// 父頁面的攝影機追蹤輸入，直接注入速度場
addEventListener('message', e => {
  const m = e.data;
  if (!m) return;

  // 注音承受壓力後破裂：用字本身的顏色，在同一位置注入染料與爆裂速度。
  if (m.type === 'bopomofo-burst') {
    const x = Math.max(0, Math.min(1, Number(m.x) || 0.5));
    const y = 1 - Math.max(0, Math.min(1, Number(m.y) || 0.5));
    const sourceColor = typeof m.color === 'string' ? m.color.toUpperCase() : '#A99BEF';
    // 柔和泡泡色一對一轉成高彩度墨色，避免粉彩大量疊加後變白。
    const vividInkMap = {
      '#A99BEF': '#6438FF', // 電紫
      '#C7B8F5': '#9A45FF', // 亮紫
      '#E7B7D4': '#FF168F', // 桃紅
      '#F2C7D9': '#FF4C68', // 珊瑚紅
      '#A9CBE8': '#087CFF', // 寶藍
      '#B8DDE0': '#00CDD5', // 湖水青
      '#D4C5E8': '#C527FF', // 洋紅紫
      '#E8D6C1': '#FF9A00'  // 橘黃
    };
    const color = new THREE.Color(vividInkMap[sourceColor] || sourceColor);
    const size = Math.max(0.012, Math.min(0.15, Number(m.radius) || 0.04));
    const force = Math.max(0.5, Math.min(1.35, Number(m.pressure) || 0.72));
    const radiusMul = 0.85 + size * 14;

    // 先形成濃厚核心，再堆疊幾團柔和的雲塊，變成一坨蓬鬆的雲霧，
    // 而不是噴射流線或旋轉甩出的細絲。
    dropInk(x, y, color, 0.5 * force, radiusMul);

    // 第一拍：幾團雲塊緊貼著核心堆疊，速度很慢，讓它們黏在一起而不是飛濺出去。
    const puffCount = 5;
    for (let j = 0; j < puffCount; j++) {
      const puffAngle = j / puffCount * Math.PI * 2 + Math.random() * 0.4;
      const puffDistance = size * (0.14 + Math.random() * 0.32);
      const px = Math.max(0.01, Math.min(0.99, x + Math.cos(puffAngle) * puffDistance));
      const py = Math.max(0.01, Math.min(0.99, y + Math.sin(puffAngle) * puffDistance));
      const variant = color.clone().lerp(new THREE.Color('#ffffff'), Math.random() * 0.12);
      splatDye(px, py, inkAbsorption(variant, 0.13 + Math.random() * 0.12), 0.68 + Math.random() * 0.5);
      splatVelocity(
        px,
        py,
        Math.cos(puffAngle) * (12 + Math.random() * 20) * force,
        Math.sin(puffAngle) * (12 + Math.random() * 20) * force - 6,
        1.0 + Math.random() * 0.7
      );
    }

    // 第二拍：陸續補上更多柔和雲塊，只用緩慢上浮的速度，不再切向旋轉甩出捲曲細絲。
    const softCount = Math.round(3 + size * 14);
    for (let i = 0; i < softCount; i++) {
      setTimeout(() => {
        const angle = i / softCount * Math.PI * 2 + Math.random() * 0.6;
        const distance = size * (0.2 + Math.random() * 0.8);
        const px = Math.max(0.01, Math.min(0.99, x + Math.cos(angle) * distance));
        const py = Math.max(0.01, Math.min(0.99, y + Math.sin(angle) * distance));
        const variant = color.clone().lerp(new THREE.Color('#ffffff'), Math.random() * 0.2);
        const inkAmount = 0.06 + Math.random() * 0.09;
        const petalSize = 0.7 + Math.random() * 1.05 + size * 5;

        splatDye(px, py, inkAbsorption(variant, inkAmount), petalSize);

        splatVelocity(
          px,
          py,
          (Math.random() - 0.5) * 16 * force,
          -6 - Math.random() * 14 * force,
          1.3 + Math.random() * 1.2
        );
      }, i * 55 + Math.random() * 130);
    }
    lastInteraction = performance.now();
    return;
  }

  // 資料點被指到／離開：推開墨水顯示文物、或讓墨自然回流
  if (m.type === 'artifact-focus') {
    const fx = Math.max(0, Math.min(1, Number(m.x) || 0));
    const fy = 1 - Math.max(0, Math.min(1, Number(m.y) || 0));
    focusArtifact(fx, fy);
    lastInteraction = performance.now();
    return;
  }
  if (m.type === 'artifact-blur') { activeClear = null; return; }
  // 父頁面覆蓋層轉發的滑鼠移動：只擾動水流，不加墨（等同原本的 pointermove 行為）
  if (m.type === 'pointer-motion') {
    const x = Math.max(0, Math.min(1, Number(m.x) || 0));
    const y = 1 - Math.max(0, Math.min(1, Number(m.y) || 0));
    const dx = Number(m.dx) || 0, dy = -(Number(m.dy) || 0);
    if (Math.abs(dx) + Math.abs(dy) > 1e-6) splatVelocity(x, y, dx * config.SPLAT_FORCE, dy * config.SPLAT_FORCE, 1.4);
    lastInteraction = performance.now();
    return;
  }
  if (m.type !== 'camera-motion') return;
  const x = Math.max(0, Math.min(1, Number(m.x) || 0.5));
  const y = 1 - Math.max(0, Math.min(1, Number(m.y) || 0.5));
  const dx = Number(m.dx) || 0, dy = -(Number(m.dy) || 0);
  const strength = Math.max(0.08, Math.min(1, Number(m.strength) || 0));
  splatVelocity(x, y, dx * config.SPLAT_FORCE * 1.6, dy * config.SPLAT_FORCE * 1.6, 2.5 + strength * 3.0);
  parent.postMessage({ type: 'ink-motion', x, y: 1 - y, strength }, '*');
  lastInteraction = performance.now();
});

function applyPointer() {
  if (!pointer.moved) return;
  pointer.moved = false;
  const dx = pointer.x - pointer.px;
  const dy = pointer.y - pointer.py;
  if (Math.abs(dx) + Math.abs(dy) < 1e-6) return;
  const fx = dx * config.SPLAT_FORCE;
  const fy = dy * config.SPLAT_FORCE;
  // 移動は水流だけを擾動し、墨は加えない
  splatVelocity(pointer.x, pointer.y, fx, fy, pointer.down ? 2.0 : 1.4);
}

let activeClear = null;
let lastClear = 0;
function maintainClear(now) {
  if (!activeClear || now - lastClear < 90) return;
  clearDye(activeClear.x, activeClear.y, 5.2, 1.15);
  clearDye(activeClear.cardX, activeClear.y, 10.5, 1.08);
  lastClear = now;
}
// 只有父頁面確認游標指到資料點時，才把墨向外推開露出文物（停留在空白處不觸發）
function focusArtifact(x, y) {
  const wasIdle = !activeClear;
  if (wasIdle) {
    for (let i = 0; i < 12; i++) {
      const angle = i / 12 * Math.PI * 2;
      const ox = Math.cos(angle) * .018;
      const oy = Math.sin(angle) * .018;
      splatVelocity(x + ox, y + oy, Math.cos(angle) * 980, Math.sin(angle) * 980, 3.4);
    }
  }
  const cardX = Math.max(.08, Math.min(.92, x + (x > .68 ? -.09 : .09)));
  activeClear = { x, y, cardX };
}

/* ── 自動演出: 滴下と緩い水流 ── */
let autoFlow = true;
let nextDrop = Infinity; // 固定館藏圖，不再持續隨機新增資料
let nextStir = 420;
let dataPhase = 0;
const FIXED_DATA = [
  [.24,.34,.94], [.32,.42,.58], [.19,.55,.24],
  [.42,.67,.86], [.48,.57,.52], [.55,.72,.20],
  [.68,.36,.90], [.75,.45,.48], [.82,.32,.18],
  [.72,.68,.82], [.82,.75,.44], [.58,.27,.16]
];

function autoUpdate(now, dt) {
  if (!autoFlow) return;
  const recentlyActive = now - lastInteraction < 1200;
  nextDrop -= dt * 1000;
  if (nextDrop <= 0) {
    // 館藏資料持續流入：沿著數條緩慢漂移的資料河落墨
    dataPhase += 0.19;
    const lane = Math.floor(Math.random() * 5);
    const x = 0.08 + Math.random() * 0.84;
    const baseY = 0.16 + lane * 0.17;
    const y = Math.max(0.08, Math.min(0.92, baseY + Math.sin(dataPhase + x * 5.0) * 0.055));
    const c = INKS.sumi;
    // 關聯分級：少量強關聯、中量中關聯、多數弱關聯
    const roll = Math.random();
    const relation = roll < 0.13
      ? 0.82 + Math.random() * 0.18
      : roll < 0.48
        ? 0.34 + Math.random() * 0.30
        : 0.05 + Math.random() * 0.18;
    const inkStrength = relation > 0.8
      ? 0.78 + relation * 0.42
      : relation > 0.3
        ? 0.14 + relation * 0.38
        : 0.025 + relation * 0.22;
    dropInk(x, y, c, inkStrength, 0.48 + relation * 1.05);

    // 偶爾在附近補一滴黑墨，形成資料群聚
    if (Math.random() < 0.22) {
      const c2 = INKS.sumi;
      const x2 = Math.min(Math.max(x + (Math.random() - 0.5) * 0.16, 0.08), 0.92);
      const y2 = Math.min(Math.max(y + (Math.random() - 0.5) * 0.16, 0.08), 0.92);
      setTimeout(() => dropInk(x2, y2, c2, 0.035 + relation * 0.14, 0.42 + relation * 0.55), 90 + Math.random() * 160);
    }
    nextDrop = (reducedMotion ? 900 : recentlyActive ? 420 : 230)
      + Math.random() * (reducedMotion ? 700 : recentlyActive ? 420 : 360);
  }

  // 弱い"水流"で全体をゆっくり巡らせる
  nextStir -= dt * 1000;
  if (!reducedMotion && nextStir <= 0) {
    const t = now * 0.00012;
    const cx = 0.5 + Math.sin(t * 1.7) * 0.3;
    const cy = 0.5 + Math.cos(t * 1.1) * 0.3;
    const a = t * 6.0 + Math.random() * 1.5;
    splatVelocity(cx, cy, Math.cos(a) * 130, Math.sin(a) * 130, 14);
    nextStir = 520 + Math.random() * 620;
  }
}

/* ── 洗い流し ── */
let washing = 0;
function wash() { washing = 1.6; }

/* ── シミュレーションステップ ── */
function step(dt) {
  // curl
  curlMat.uniforms.uVelocity.value = velocity.read.texture;
  curlMat.uniforms.uTexel.value.copy(velocity.texel);
  blit(curlMat, curlRT);

  // vorticity confinement
  vorticityMat.uniforms.uVelocity.value = velocity.read.texture;
  vorticityMat.uniforms.uCurl.value = curlRT.texture;
  vorticityMat.uniforms.uTexel.value.copy(velocity.texel);
  vorticityMat.uniforms.uCurlStrength.value = config.CURL;
  vorticityMat.uniforms.uDt.value = dt;
  blit(vorticityMat, velocity.write);
  velocity.swap();

  // divergence
  divergeMat.uniforms.uVelocity.value = velocity.read.texture;
  divergeMat.uniforms.uTexel.value.copy(velocity.texel);
  blit(divergeMat, divergeRT);

  // pressure: 減衰させてから反復
  clearMat.uniforms.uTexture.value = pressure.read.texture;
  clearMat.uniforms.uValue.value = 0.8;
  blit(clearMat, pressure.write);
  pressure.swap();

  pressureMat.uniforms.uDivergence.value = divergeRT.texture;
  pressureMat.uniforms.uTexel.value.copy(velocity.texel);
  for (let i = 0; i < config.PRESSURE_ITER; i++) {
    pressureMat.uniforms.uPressure.value = pressure.read.texture;
    blit(pressureMat, pressure.write);
    pressure.swap();
  }

  // gradient subtract
  gradientMat.uniforms.uPressure.value = pressure.read.texture;
  gradientMat.uniforms.uVelocity.value = velocity.read.texture;
  gradientMat.uniforms.uTexel.value.copy(velocity.texel);
  blit(gradientMat, velocity.write);
  velocity.swap();

  // advect velocity
  advectMat.uniforms.uVelocity.value = velocity.read.texture;
  advectMat.uniforms.uSource.value = velocity.read.texture;
  advectMat.uniforms.uTexel.value.copy(velocity.texel);
  advectMat.uniforms.uDt.value = dt;
  advectMat.uniforms.uDissipation.value = config.VEL_DISSIPATION;
  blit(advectMat, velocity.write);
  velocity.swap();

  // advect dye
  const dyeDis = config.DYE_DISSIPATION + (washing > 0 ? 2.4 : 0);
  advectMat.uniforms.uVelocity.value = velocity.read.texture;
  advectMat.uniforms.uSource.value = dye.read.texture;
  advectMat.uniforms.uTexel.value.copy(dye.texel);
  advectMat.uniforms.uDissipation.value = dyeDis;
  blit(advectMat, dye.write);
  dye.swap();

  if (washing > 0) washing -= dt;
}

function captureBaseline() {
  clearMat.uniforms.uTexture.value = dye.read.texture;
  clearMat.uniforms.uValue.value = 1;
  blit(clearMat, baselineDye);
  baselineReady = true;
}
function restoreBaseline(dt) {
  if (!baselineReady || activeClear) return;
  restoreMat.uniforms.uCurrent.value = dye.read.texture;
  restoreMat.uniforms.uBaseline.value = baselineDye.texture;
  restoreMat.uniforms.uDt.value = dt;
  blit(restoreMat, dye.write);
  dye.swap();
}

/* ── メインループ ── */
let lastT = performance.now();
function frame(now) {
  requestAnimationFrame(frame);
  let dt = (now - lastT) / 1000;
  lastT = now;
  dt = Math.min(dt, 1 / 30);
  if (dt <= 0) return;

  applyPointer();
  maintainClear(now);
  autoUpdate(now, dt);
  step(dt);
  // 彩色墨水由每個破裂注音生成並持續留在畫面中。

  displayMat.uniforms.uDye.value = dye.read.texture;
  displayMat.uniforms.uTexel.value.copy(dye.texel);
  displayMat.uniforms.uTime.value = now * 0.001;
  blit(displayMat, null);
}

/* ── 初期演出: 三滴 ── */
function seed() {
  // 每一點對應固定館藏節點，位置與關係圖保持一致
  const points = FIXED_DATA;
  const edges = [
    [0,1,.92],[0,2,.68],[1,9,.46],[3,4,.94],[3,5,.82],[3,9,.62],
    [4,5,.78],[6,7,.96],[6,8,.58],[7,8,.76],[9,10,.7],[10,11,.55]
  ];
  // 先建立固定資料墨脈：不是畫線，而是沿關聯路徑落下連續小墨滴，交給流體自行融合
  edges.forEach((e, edgeIndex) => {
    const a = points[e[0]], b = points[e[1]], relation = e[2];
    const bend = (edgeIndex % 2 ? 1 : -1) * (.035 + relation * .025);
    for (let step = 1; step < 12; step++) {
      const t = step / 12;
      const x = a[0] + (b[0] - a[0]) * t;
      const screenY = a[1] + (b[1] - a[1]) * t + Math.sin(Math.PI * t) * bend;
      const strength = .075 + relation * .16;
      setTimeout(() => dropInk(x, 1 - screenY, INKS.sumi, strength, .7 + relation * 1.05), 120 + edgeIndex * 24 + step * 11);
    }
  });
  points.forEach((p, i) => {
    const relation = p[2];
    const strength = relation > .75 ? 1.45 : relation > .35 ? .78 : .34;
    // 每個館藏節點由多滴墨構成聚落，保留強／中／弱關聯的濃淡層次
    for (let ring = 0; ring < 4; ring++) {
      const angle = i * 1.7 + ring * Math.PI * .5;
      const offset = ring === 0 ? 0 : .006 + ring * .003;
      setTimeout(() => dropInk(
        p[0] + Math.cos(angle) * offset,
        1 - p[1] + Math.sin(angle) * offset,
        INKS.sumi,
        strength * (ring === 0 ? 1 : .46),
        1.15 + relation * 1.9 + ring * .18
      ), i * 55 + ring * 24);
    }
  });
}

/* ── UI ── */
const hintEl = document.getElementById('hint');
let hintHidden = false;
function hideHint() {
  if (hintHidden) return;
  hintHidden = true;
  hintEl.classList.add('gone');
}
setTimeout(hideHint, 9000);

document.getElementById('inks').addEventListener('click', e => {
  const btn = e.target.closest('.ink');
  if (!btn) return;
  inkMode = btn.dataset.ink;
  document.querySelectorAll('.ink').forEach(b =>
    b.setAttribute('aria-pressed', String(b === btn)));
});

const autoBtn = document.getElementById('autoBtn');
autoBtn.addEventListener('click', () => {
  autoFlow = !autoFlow;
  autoBtn.setAttribute('aria-pressed', String(autoFlow));
});

document.getElementById('washBtn').addEventListener('click', wash);

addEventListener('keydown', e => {
  if (e.code === 'Space') {
    e.preventDefault();
    dropInk(0.2 + Math.random() * 0.6, 0.2 + Math.random() * 0.6, currentInkColor(true), 0.8 + Math.random() * 0.6);
    hideHint();
  }
  if (e.key === 'x' || e.key === 'X') wash();
});

/* ── リサイズ ── */
addEventListener('resize', () => {
  renderer.setSize(innerWidth, innerHeight);
  S = simSizes();
  velocity.resize(S.sw, S.sh);
  pressure.resize(S.sw, S.sh);
  curlRT.setSize(S.sw, S.sh);
  divergeRT.setSize(S.sw, S.sh);
  dye.resize(S.dw, S.dh);
  baselineDye.setSize(S.dw, S.dh);
  baselineReady = false;
});

requestAnimationFrame(frame);
})();
