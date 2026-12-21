# SparkDash Sidecar Surgeon Panel

`sparkdash_sidecar_panel.patch` adds a live **Sidecar Surgeon** UI panel and Express proxy routes to SparkDash so you can monitor, load, clear, and hot-swap `alpha` across the 4-slot GPU low-rank sidecar bank without restarting the TensorFold server.

## Included Changes

- `server/sidecarProxy.js` — Express proxy routes under `/api/sparks/:id/sidecars/*` forwarding to the local `sidecar_ctl.py` HTTP daemon (`127.0.0.1:8890` by default).
- `server/index.js` — Registers the sidecar proxy routes and local LLM activity route.
- `src/components/SparkPage/SidecarSurgeonPanel.tsx` — React control panel for slot status, `alpha` sliders, load/clear controls, and `SELFWRITE` job triggers.
- `src/components/SparkPage/SparkPage.tsx` — Mounts the panel on local Spark pages when an LLM service is active.

## Apply

```bash
cd /path/to/sparkDash
git apply /path/to/Qwen4-35B-XENO-DGX-Spark/sparkdash/sparkdash_sidecar_panel.patch
```

Then start the control daemon (`sidecar/sidecar_ctl.py`) and configure `sidecarCtlUrl` if using a non-default port.
