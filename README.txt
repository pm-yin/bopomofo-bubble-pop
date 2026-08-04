墨生萬象 — GPU Fluid (ink-fluid.html)

啟動方式：
1. 在這個資料夾開啟終端機。
2. 執行：python -m http.server 8000
3. 瀏覽器開啟：http://localhost:8000/ink-fluid.html

檔案說明：
- ink-fluid.html：主頁面。
- manus-fluid.js：GPU 流體模擬與彩色墨水注入。
- three.min.js：流體模擬所需的 Three.js。
- index.html：轉址到 ink-fluid.html，方便部署到 GitHub Pages 後可直接開啟根網址。

部署到 GitHub Pages：
1. 將本資料夾 push 到 GitHub repo。
2. 到 repo 的 Settings > Pages，Source 選擇要部署的分支（例如 main）與根目錄 (/)。
3. 部署完成後可透過根網址或 .../ink-fluid.html 開啟頁面。
