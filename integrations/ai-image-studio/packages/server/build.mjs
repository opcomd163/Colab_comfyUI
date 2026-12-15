import { readFile } from 'node:fs/promises';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

// Read the local Drive sync result only when packaging the plugin.
const manifest = new URL('../../../../configs/drive_manifest.json', import.meta.url);
let launchUrl = '';
try {
  const data = JSON.parse((await readFile(manifest, 'utf8')).replace(/^\uFEFF/, ''));
  launchUrl = data.notebooks?.['colab_comfyui.ipynb']?.colab_url;
  if (typeof launchUrl !== 'string' || !/^https:\/\/colab\.research\.google\.com\/drive\/[\w-]+$/.test(launchUrl)) {
    throw new Error('Invalid colab_comfyui.ipynb link in drive_manifest.json');
  }
} catch (error) {
  if (error.code !== 'ENOENT') throw error;
  console.warn('No Drive manifest. Set the Colab launch URL in the backend editor.');
}

await build({
  define: { __COLAB_LAUNCH_URL__: JSON.stringify(launchUrl) },
  absWorkingDir: fileURLToPath(new URL('.', import.meta.url)),
  entryPoints: ['src/index.ts'],
  outfile: process.argv[2] ?? 'dist/index.js',
  bundle: true,
  platform: 'node',
  format: 'esm',
  target: 'node22.15',
  external: ['sharp'],
  logLevel: 'info',
});
