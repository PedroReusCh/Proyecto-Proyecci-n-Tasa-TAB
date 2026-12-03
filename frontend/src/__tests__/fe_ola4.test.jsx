import { describe, it, expect } from 'vitest';
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { resolve, dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const FRONTEND_DIR = resolve(__dirname, '../..');
const SRC_DIR = resolve(FRONTEND_DIR, 'src');

function collectSourceFiles(dir) {
  const entries = readdirSync(dir);
  const files = [];
  for (const entry of entries) {
    const fullPath = resolve(dir, entry);
    const stats = statSync(fullPath);
    if (stats.isDirectory()) {
      files.push(...collectSourceFiles(fullPath));
    } else if (/\.(js|jsx)$/.test(entry)) {
      files.push(fullPath);
    }
  }
  return files;
}

describe('FE-12: Higiene ESLint, entorno Vitest y documentación frontend/README.md', () => {
  it('verifica que src/ no contiene directivas de supresión ESLint en comentarios ni variable muerta selectedFile', () => {
    const files = collectSourceFiles(SRC_DIR);
    const disableCommentRegex = new RegExp('(?:\\/\\/.*eslint-' + 'disable|\\/\\*[\\s\\S]*?eslint-' + 'disable)');
    const deadVarRegex = new RegExp('\\bselected' + 'File\\b');

    expect(files.length).toBeGreaterThan(0);

    for (const filePath of files) {
      const rel = relative(FRONTEND_DIR, filePath).replace(/\\/g, '/');
      const content = readFileSync(filePath, 'utf8');

      expect(content, `${rel} contiene supresión en comentarios`).not.toMatch(disableCommentRegex);

      if (!rel.startsWith('src/__tests__/')) {
        expect(content, `${rel} contiene identificador obsoleto`).not.toMatch(deadVarRegex);
      }
    }
  });

  it('consolida los globales de Vitest en eslint.config.js para src/__tests__ y archivos *.test', () => {
    const eslintConfig = readFileSync(resolve(FRONTEND_DIR, 'eslint.config.js'), 'utf8');

    expect(eslintConfig).toMatch(/src\/__tests__\/\*\*\/\*\.{js,jsx}/);
    expect(eslintConfig).toMatch(/\*\*\/\*\.test\.{js,jsx}/);

    const expectedGlobals = [
      'describe',
      'it',
      'expect',
      'vi',
      'beforeEach',
      'afterEach',
      'beforeAll',
      'afterAll',
    ];
    for (const globalName of expectedGlobals) {
      expect(eslintConfig).toMatch(new RegExp(`\\b${globalName}:\\s*['"]readonly['"]`));
    }
  });

  it('documenta frontend/README.md en español con arquitectura, variables de entorno, proxies, estándares y comandos', () => {
    const readme = readFileSync(resolve(FRONTEND_DIR, 'README.md'), 'utf8');

    // Sin restos de la plantilla genérica de Vite en inglés
    expect(readme).not.toMatch(/This template provides a minimal setup/i);
    expect(readme).not.toMatch(/Expanding the ESLint configuration/i);
    expect(readme).not.toMatch(/React Compiler is not enabled/i);

    // Arquitectura modular
    expect(readme).toMatch(/src\/App\.jsx/);
    expect(readme).toMatch(/src\/components\//);
    expect(readme).toMatch(/src\/hooks\//);
    expect(readme).toMatch(/src\/services\//);
    expect(readme).toMatch(/src\/constants\//);
    expect(readme).toMatch(/src\/utils\//);

    // Variables de entorno y proxies
    expect(readme).toMatch(/VITE_API_URL/);
    expect(readme).toMatch(/\/api/);
    expect(readme).toMatch(/vite\.config\.js/);
    expect(readme).toMatch(/nginx\.conf/);

    // Estándares implementados
    expect(readme).toMatch(/ErrorBoundary/);
    expect(readme).toMatch(/AbortController/);
    expect(readme).toMatch(/WCAG 2\.1 AA/);
    expect(readme).toMatch(/validaci[oó]n/i);

    // Comandos
    expect(readme).toMatch(/npm run dev/);
    expect(readme).toMatch(/npm run build/);
    expect(readme).toMatch(/npm run lint/);
    expect(readme).toMatch(/npm test/);
    expect(readme).toMatch(/npm run test:watch/);
  });
});
