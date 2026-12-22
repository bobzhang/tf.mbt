// Tells visitors in advance if the demos can not work for them.
(async () => {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  if (adapter) return;
  const status = document.getElementById('status');
  status.textContent = !window.isSecureContext
    ? 'WebGPU only works on pages that are opened with https.'
    : navigator.gpu
      ? 'This browser supports WebGPU, but found no GPU that it can use.'
      : 'These demos need WebGPU, which this browser does not offer. Try a current version of Chrome, Edge or Safari.';
  status.hidden = false;
})();
