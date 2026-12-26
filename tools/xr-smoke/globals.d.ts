// Installed by IWER and by Playwright's page.exposeFunction.
interface Navigator { xr: import('iwer').XRSystem }
declare const XRGPUBinding: typeof import('iwer').XRGPUBinding;
interface Window {
  savePNG(name: string, base64: string): Promise<void>;
  runSmoke(config: object): Promise<object>;
  smokeReport: object;
}
