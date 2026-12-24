// CareVision AI Frontend API Configuration (Production: Vercel -> SnapDeploy ONNX API)
// Automatically uses same-origin locally or on SnapDeploy, and points Vercel
// directly to the live SnapDeploy ONNX FastAPI backend.
(function () {
  const host = window.location.hostname;
  const isSameOrigin =
    host === "localhost" ||
    host === "127.0.0.1" ||
    host.endsWith(".snapdeploy.app");

  window.CAREVISION_API_URL =
    window.CAREVISION_API_URL ||
    (isSameOrigin ? "" : "https://carevision-ai-efc94.containers.snapdeploy.app");
})();
