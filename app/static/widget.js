// Виджет для встраивания консультанта в сайт EnergyTool одной строкой:
//   <script src="https://<адрес-сервиса>/widget.js" defer></script>
// Добавляет плавающую кнопку; по клику открывает чат в iframe (/?embed=1).
(function () {
  if (window.__energytoolWidget) return;
  window.__energytoolWidget = true;
  var origin = new URL(document.currentScript.src).origin;

  var btn = document.createElement("button");
  btn.type = "button";
  btn.setAttribute("aria-label", "Открыть ИИ-консультанта EnergyTool");
  btn.textContent = "⚡ Консультант";
  btn.style.cssText = "position:fixed;right:20px;bottom:20px;z-index:2147483000;border:0;border-radius:999px;" +
    "padding:12px 18px;background:#e30611;color:#fff;font:600 15px/1 system-ui,sans-serif;cursor:pointer;" +
    "box-shadow:0 6px 20px rgba(0,0,0,.2)";

  var frame = document.createElement("iframe");
  frame.title = "ИИ-консультант EnergyTool";
  frame.src = origin + "/?embed=1";
  frame.style.cssText = "position:fixed;right:20px;bottom:76px;z-index:2147483000;width:400px;height:620px;" +
    "max-width:calc(100vw - 40px);max-height:calc(100vh - 100px);border:0;border-radius:16px;" +
    "box-shadow:0 10px 40px rgba(0,0,0,.25);display:none;background:#fff";

  btn.onclick = function () {
    var open = frame.style.display === "none";
    frame.style.display = open ? "block" : "none";
    btn.textContent = open ? "✕ Закрыть" : "⚡ Консультант";
  };
  document.body.appendChild(frame);
  document.body.appendChild(btn);
})();
