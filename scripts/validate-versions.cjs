const fs = require('fs');

function readJsonVersion(path) {
  const data = JSON.parse(fs.readFileSync(path, 'utf8'));
  if (!data.version) throw new Error(path + ': missing version');
  return data.version;
}

const pkgVersion = readJsonVersion('package.json');
const tauriVersion = readJsonVersion('src-tauri/tauri.conf.json');

const cargoToml = fs.readFileSync('src-tauri/Cargo.toml', 'utf8');
const cargoMatch = cargoToml.match(/^version\s*=\s*"([^"]+)"/m);
if (!cargoMatch) throw new Error('src-tauri/Cargo.toml: missing version');
const cargoVersion = cargoMatch[1];

const versions = {
  'package.json': pkgVersion,
  'src-tauri/tauri.conf.json': tauriVersion,
  'src-tauri/Cargo.toml': cargoVersion,
};
console.log('Versions:', versions);

const distinct = new Set(Object.values(versions));
if (distinct.size !== 1) {
  console.error('Version mismatch between manifests');
  process.exit(1);
}

const version = [...distinct][0];
const tag = process.env.GITHUB_REF_NAME || '';
if (tag && tag.startsWith('v')) {
  if (tag !== 'v' + version) {
    console.error('Tag ' + tag + ' does not match manifest version v' + version);
    process.exit(1);
  }
}

console.log('All versions consistent:', version);