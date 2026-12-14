import {execFileSync} from 'node:child_process';
import {resolve} from 'node:path';

const [branch, path, base = 'HEAD'] = process.argv.slice(2);
if (!branch || !path) throw Error('Usage: node tools/worktree-new.mts <branch> <directory> [base]');
const git = (...args: string[]) => execFileSync('git', args, {encoding: 'utf8'}).trim();
git('check-ref-format', '--branch', branch);
const commit = git('rev-parse', '--verify', '--end-of-options', base + '^{commit}');
const directory = resolve(path);
git('worktree', 'add', '-b', branch, '--', directory, commit);
console.log(JSON.stringify({branch, directory, commit}));
