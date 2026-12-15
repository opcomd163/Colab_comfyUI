import { StudioError } from './errors.js';
import { parseHttpUrl } from './httpUrl.js';
import type { Backend, BackendStatusEntry } from './schema.js';

export type HttpProbeResult = Pick<BackendStatusEntry, 'summary'> & {
  status: 'ready' | 'error';
  http_status?: number;
  latency_ms: number;
};

// A tunnel login page or an expired tunnel can also return HTTP 200.
async function isComfyStats(response: Response): Promise<boolean> {
  const reader = response.body?.getReader();
  if (!reader) return false;
  const decoder = new TextDecoder();
  let remaining = 256 * 1024;
  let text = '';
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      remaining -= value.byteLength;
      if (remaining < 0) return false;
      text += decoder.decode(value, { stream: true });
    }
    const stats = JSON.parse(text + decoder.decode());
    return !!stats?.system && typeof stats.system === 'object' && !Array.isArray(stats.system)
      && Array.isArray(stats.devices);
  } catch (error) {
    if (error instanceof SyntaxError) return false;
    throw error;
  } finally {
    void reader.cancel().catch(() => {});
  }
}

export async function probeHttpBackend(backend: Backend, fetchImpl: typeof fetch = fetch): Promise<HttpProbeResult> {
  if (!backend.enabled) throw new StudioError('backend_disabled', '此后端已停用。');
  if (backend.type !== 'http_comfy' && backend.type !== 'cloud_api') {
    throw new StudioError('probe_not_supported', '此后端不支持 HTTP 探测。');
  }
  const baseUrl = parseHttpUrl(backend.base_url);
  if (!baseUrl) throw new StudioError('invalid_base_url', '请为此后端配置有效的 HTTP 或 HTTPS 服务地址。');
  if (baseUrl.hostname.toLowerCase().endsWith('.invalid')) {
    return { status: 'error', summary: '尚未填写实际隧道地址，请在「管理 → 后端」更新 base_url', latency_ms: 0 };
  }
  const target = backend.type === 'http_comfy' ? new URL('/system_stats', baseUrl) : baseUrl;
  const started = performance.now();
  const signal = AbortSignal.timeout(5000);
  try {
    const response = await fetchImpl(target, { method: 'GET', redirect: 'manual', signal, credentials: 'omit' });
    let hint = '';
    if (backend.type === 'http_comfy' && response.ok) {
      if (!await isComfyStats(response)) hint = '未收到 ComfyUI 系统信息，请检查隧道地址或登录页';
    } else {
      void response.body?.cancel().catch(() => {});
      if (backend.type === 'http_comfy' && response.status === 401) {
        hint = '需要身份验证，请检查密码或通过 Studio_Bridge.bat 连接';
      }
    }
    const latency_ms = Math.round(performance.now() - started);
    const summary = [`HTTP ${response.status}`, `${latency_ms}ms`, hint].filter(Boolean).join(' · ');
    return { status: response.ok && !hint ? 'ready' : 'error', summary,
      http_status: response.status, latency_ms };
  } catch (error) {
    const timedOut = signal.aborted || (error instanceof Error && error.name === 'TimeoutError');
    return { status: 'error', summary: timedOut ? '连接超时 (5s)' : '连接失败', latency_ms: Math.round(performance.now() - started) };
  }
}
