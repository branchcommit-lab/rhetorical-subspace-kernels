import types
import argparse
import unicodedata
import numpy as np
import pandas as pd
from scipy.stats import binomtest, wasserstein_distance
from sklearn.metrics import roc_auc_score, average_precision_score
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
import csv, hashlib, io, json, os, re, zipfile, platform, shutil, tempfile, urllib.request
import importlib.metadata as md
assert __debug__, 'Run Python without -O; original scientific checks use assertions.'
MODE = os.environ.get('RSK_MODE', 'preflight')
BASE = Path(os.environ.get('RSK_OUTPUT', 'reproduction_output')).expanduser().resolve()
TOLERANCE = 1e-07
SYNTHETIC_CORPUS_SHA256 = 'bacf8d614096512afc20c5786bcf7b4bc233d6c6f2c8c0e212dde1c6daf14c2b'
REPOS = {'Qwen': ('Qwen/Qwen3-8B', 'b968826d9c46dd6066d109eabc6255188de91218'), 'Llama': ('positron-ai/Llama-3.1-8B-Instruct', '497df6e66b191dabfe15ccb5e1de5e84c7492a09')}
DEVELOPMENT_SOURCE = 'development'
HELDOUT_SOURCE = 'heldout'
TRANSFER_SOURCE = 'transfer'
EXTRACTION_SOURCE = 'extractor'

def hash_bytes(b):
    return hashlib.sha256(b).hexdigest()

def digest_text(s):
    return hash_bytes(s.encode('utf-8'))

def sha_file(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(2 ** 20), b''):
            h.update(b)
    return h.hexdigest()

def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(tmp, path)

def load_json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))

def stable_json(o):
    return json.dumps(o, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode('utf-8')
PACKAGE = Path(__file__).resolve().parent
contract = load_json(PACKAGE / 'protocol/method_source_contract.json')
ORIGINAL_SHA = contract['executed_source_sha256']
REFERENCE_PLAN = load_json(PACKAGE / 'protocol/transfer_design.json')
REFERENCE_TABLES = load_json(PACKAGE / 'protocol/reference_tables.json')
REFERENCE_VALUES = load_json(PACKAGE / 'protocol/reference_values.json')

def add_original_functions(ns, path, names):
    ns.setdefault('__builtins__', __builtins__)
    for name in sorted(names):
        template = METHODS[path][name]
        ns[name] = types.FunctionType(template.__code__, ns, name, template.__defaults__, template.__closure__)

def run_original_summary(path, ns):
    template = {'development': development__summary, 'heldout': heldout__summary}[path]
    types.FunctionType(template.__code__, ns, template.__name__)()

def environment_check(d):
    required = d['runtime']['packages']
    installed = {}
    mismatches = {}
    for pkg, version in required.items():
        try:
            found = md.version(pkg)
        except md.PackageNotFoundError:
            found = None
        installed[pkg] = found
        if found != version:
            mismatches[pkg] = {'required': version, 'installed': found}
    expected_python = d['runtime']['python'].split()[0]
    if platform.python_version() != expected_python:
        mismatches['python'] = {'required': expected_python, 'installed': platform.python_version()}
    return (installed, mismatches)

def acquire_models(d):
    from huggingface_hub import snapshot_download
    snapshots = {}
    for name, (repo, rev) in REPOS.items():
        m = d['model_manifest'][name]
        override = os.environ.get('RSK_' + name.upper() + '_SNAPSHOT')
        if override:
            snap = Path(override).expanduser().resolve()
        else:
            snap = Path(snapshot_download(repo_id=repo, revision=rev, allow_patterns=[r['path'] for r in m['files']], cache_dir=str(BASE / 'hf_cache')))
        assert snap.name == rev, f'{name}: supply the exact revision snapshot directory.'
        for r in m['files']:
            p = snap / r['path']
            assert p.is_file() and p.stat().st_size == r['bytes'] and (sha_file(p) == r['sha256']), f"Model checksum mismatch: {name}/{r['path']}"
        snapshots[name] = snap
        print(name, 'verified model snapshot', rev, flush=True)
    return snapshots
COMMON_NAMES = {'sha', 'digest', 'norm', 'load', 'data_bytes', 'atomic', 'fixed', 'save', 'emit', 'token_count', 'normalise_rows', 'normalise_kernel', 'feature_kernel', 'surface', 'lexical_kernels', 'fixed_bases', 'representation_kernels', 'fit_split'}

def scientific_namespace(run, plan_hash, probes):
    import numpy as np
    import unicodedata
    from sklearn.decomposition import PCA
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    from sklearn.metrics import roc_auc_score, average_precision_score
    ns = dict(np=np, Path=Path, json=json, hashlib=hashlib, os=os, unicodedata=unicodedata, Counter=Counter, defaultdict=defaultdict, PCA=PCA, TfidfVectorizer=TfidfVectorizer, StandardScaler=StandardScaler, SVC=SVC, roc_auc_score=roc_auc_score, average_precision_score=average_precision_score, RUN=run, PLAN_HASH=plan_hash, probe_parameters=probes, NAMES=('Qwen', 'Llama'), LAYERS={'Qwen': [9, 18, 27], 'Llama': [8, 16, 24]}, VIEWS=('last', 'mean', 'last5', 'last10'), SEED=20261225, RANK=6, BOOTSTRAPS=2000, ALPHA=0.0125, SYSTEMS=['surface', 'TFIDF', 'generic', 'rhetorical', 'PCA', *[f'random_{i:02d}' for i in range(8)], 'lexical_generic', 'lexical_generic_plus_rhetorical', 'generic_plus_rhetorical', 'generic_plus_PCA'])
    add_original_functions(ns, DEVELOPMENT_SOURCE, COMMON_NAMES)
    add_original_functions(ns, DEVELOPMENT_SOURCE, {'bootstrap_weights', 'auc_draws'})
    return ns

def materialise_activations(d, snapshots, run, identity):
    import numpy as np
    import torch, gc
    from transformers import AutoTokenizer, AutoModelForCausalLM
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'Original experiments require a BF16-capable CUDA GPU.'
    torch.cuda.init()
    torch.cuda.set_device(0)
    assert torch.cuda.mem_get_info()[0] / 2 ** 30 >= 19, 'At least 19 GiB free GPU memory required by original protocol.'
    extract_ns = {'np': np, 'torch': torch, 'VIEWS': ('last', 'mean', 'last5', 'last10')}
    add_original_functions(extract_ns, EXTRACTION_SOURCE, {'pool', 'extract'})
    extractor = torch.inference_mode()(extract_ns['extract'])
    rows = {}

    def collect(seq):
        for r in seq:
            h = r['input_sha256']
            text = r['input_text']
            assert digest_text(text) == h
            if h in rows:
                assert rows[h]['input_text'] == text
            else:
                rows[h] = {'input_text': text, 'contracts': []}
            if 'token_counts' in r:
                rows[h]['contracts'].append(r['token_counts'])
    collect(d['development_model_inputs'])
    collect(d['premise_inputs'])
    for p in d['panel_inputs'].values():
        collect(p['train'])
        collect(p['test'])
    collect(d['evaluation_model_inputs'])
    layers = {'Qwen': [9, 18, 27], 'Llama': [8, 16, 24]}
    for name, snap in snapshots.items():
        directory = run / 'fresh_activations' / name
        directory.mkdir(parents=True, exist_ok=True)

        def check(h):
            p = directory / (h + '.npy')
            receipt = directory / (h + '.json')
            if not receipt.is_file():
                return False
            r = load_json(receipt)
            assert r['run_identity'] == identity and r['input_sha256'] == h and (r['model'] == name)
            assert p.is_file() and sha_file(p) == r['sha256']
            a = np.load(p, allow_pickle=False)
            assert a.shape == (3, 4, 4096) and a.dtype == np.float32 and np.isfinite(a).all()
            return True
        pending = [h for h in rows if not check(h)]
        print(name, 'fresh activation tasks:', len(pending), '/', len(rows), flush=True)
        if not pending:
            continue
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True).to('cuda:0').eval()
        model.requires_grad_(False)
        assert model.config.hidden_size == 4096 and next(model.parameters()).dtype == torch.bfloat16
        for i, h in enumerate(pending, 1):
            row = rows[h]
            text = row['input_text']
            n = len(tok.encode(text, add_special_tokens=True))
            assert 0 < n <= 512
            for contract in row['contracts']:
                assert contract[name] == n, (name, h, n, contract)
            raw, count = extractor(model, tok, text, 512)
            assert count == n
            arr = np.ascontiguousarray(raw[layers[name]], dtype=np.float32)
            assert arr.shape == (3, 4, 4096) and np.isfinite(arr).all()
            p = directory / (h + '.npy')
            tmp = directory / (h + '.npy.tmp')
            with tmp.open('wb') as f:
                np.save(f, arr, allow_pickle=False)
            os.replace(tmp, p)
            atomic_json(directory / (h + '.json'), {'run_identity': identity, 'model': name, 'input_sha256': h, 'sha256': sha_file(p), 'tokens': n, 'provenance': 'fresh_model_forward_pass'})
            if i % 64 == 0 or i == len(pending):
                print(name, i, '/', len(pending), flush=True)
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
    return len(rows)

def stack_rows(run, name, rows):
    import numpy as np
    directory = run / 'fresh_activations' / name
    out = []
    for r in rows:
        h = r['input_sha256']
        p = directory / (h + '.npy')
        receipt = load_json(directory / (h + '.json'))
        assert sha_file(p) == receipt['sha256'] and receipt['provenance'] == 'fresh_model_forward_pass'
        a = np.load(p, allow_pickle=False)
        assert a.shape == (3, 4, 4096) and a.dtype == np.float32
        out.append(a)
    return np.stack(out)

def fresh_fit(d, run, identity):
    import numpy as np
    c = scientific_namespace(run / 'development', identity, d['probe_parameters'])
    q = scientific_namespace(run / 'heldout', identity, d['probe_parameters'])
    e = scientific_namespace(run / 'transfer', identity, d['probe_parameters'])
    add_original_functions(e, TRANSFER_SOURCE, {'sha', 'digest', 'load', 'encoded', 'atomic', 'fixed', 'save', 'close', 'one_view_kernels', 'fit_checkpoint', 'auc_values', 'sample_indices'})
    e.update(CHECKPOINTS=run / 'transfer' / 'checkpoints', new_fits=0, reused_fits=0, SAMPLING_SEED=20261227, SYSTEMS=['generic', 'rhetorical', 'PCA', *[f'random_{i:02d}' for i in range(8)]])
    dev = [{**r, **i} for r, i in zip(d['development_membership'], d['development_model_inputs'])]
    held = d['evaluation_model_inputs']
    premise = d['premise_inputs']
    panels = d['panel_inputs']
    all_c = []
    all_d = []
    layer_results = []
    learning_results = []
    replay = []

    def fit(ns, name, train, test, split_id, experiment, group_field='group'):
        arrays = stack_rows(run, name, train + test)
        labels = np.asarray([int(r['label']) for r in train + test])
        text = [r['input_text'] for r in train + test]
        result = ns['fit_split'](name, split_id, experiment, arrays, text, labels, len(train), [r['key'] for r in test], [r[group_field] for r in test], ns['fixed_bases'](name))
        return result
    for name in ('Qwen', 'Llama'):
        for fold in d['development_folds']:
            tr = [dev[i] for i in fold['train']]
            te = [dev[i] for i in fold['test']]
            group = 'source_domain_proxy' if fold['source_domain_proxy_grouped'] else 'group'
            all_c.append(fit(c, name, tr, te, fold['id'], fold['experiment'], group))
        av = [r for r in dev if r['collection'] == 'AVeriTeC']
        for dataset in ('CREPE', 'FalseQA'):
            tr = [r for r in premise if r['dataset'] == dataset]
            label = dataset + '_to_AVeriTeC'
            all_c.append(fit(c, name, tr, av, label, label))
        panel = panels['CREPE_to_FalseQA']
        label = 'development_method_replay'
        replay.append(fit(q, name, panel['train'], panel['test'], label, label))
        for dataset in ('FalseQA', 'AVeriTeC', 'BuzzfeedUSE'):
            tr = panel['train'] if dataset == 'FalseQA' else [r for r in dev if r['collection'] == dataset]
            te = [r for r in held if r['collection'] == dataset]
            label = 'CREPE_to_FalseQA_confirmation' if dataset == 'FalseQA' else dataset + '_reserved_evaluation'
            all_d.append(fit(q, name, tr, te, label, label, 'source_domain_proxy' if dataset == 'BuzzfeedUSE' else 'group'))
        bases = e['fixed_bases'](name)
        for direction, panel in panels.items():
            training = panel['train']
            evaluation = panel['test']
            train_arrays = stack_rows(run, name, training)
            test_arrays = stack_rows(run, name, evaluation)
            arrays = np.concatenate([train_arrays, test_arrays])
            for li, vi in product(range(3), range(4)):
                result = e['fit_checkpoint'](name, direction, f'view-{li}-{vi}', training, evaluation, lambda: e['one_view_kernels'](arrays, len(training), name, li, vi, bases))
                layer_results.append({'model': name, 'direction': direction, 'layer_index': e['LAYERS'][name][li], 'layer_position': li, 'pooling': e['VIEWS'][vi], **e['auc_values'](result)})
            for subset in REFERENCE_PLAN['training_subsets'][direction]:
                selected = e['sample_indices'](training, subset['size'], subset['repeat'], direction)
                assert selected == subset['indices']
                train = [training[i] for i in selected]
                combined = np.concatenate([train_arrays[selected], test_arrays])
                result = e['fit_checkpoint'](name, direction, f"learning-{subset['size']}-{subset['repeat']}", train, evaluation, lambda: e['representation_kernels'](combined, len(train), bases, name))
                learning_results.append({'model': name, 'direction': direction, 'training_records': subset['size'], 'repeat': subset['repeat'], **e['auc_values'](result)})
            del arrays, train_arrays, test_arrays
    assert len(all_c) == 28 and sum((len(r['systems']) for r in all_c)) == 476
    assert len(all_d) == 6 and sum((len(r['systems']) for r in all_d)) == 102 and (len(replay) == 2)
    assert len(layer_results) == 48 and len(learning_results) == 64 and (e['new_fits'] + e['reused_fits'] == 1232)
    c['all_results'] = all_c
    run_original_summary(DEVELOPMENT_SOURCE, c)
    q['results'] = all_d
    q['BOOTSTRAPS'] = 10000
    run_original_summary(HELDOUT_SOURCE, q)
    atomic_json(run / 'transfer' / 'layer_view_results.json', layer_results)
    atomic_json(run / 'transfer' / 'learning_curve_results.json', learning_results)
    return {'development': c['summaries'], 'heldout': q['summaries'], 'primary': q['primary_results'], 'primary_joint_success': q['joint_success'], 'layers': layer_results, 'learning': learning_results, 'heldout_predictions': all_d, 'development_replay': replay, 'fit_counts': {'development': 476, 'heldout': 102, 'method_replay': 34, 'transfer': 1232}}

def verify_fresh(results, run):
    import numpy as np
    reference = REFERENCE_TABLES
    checks = []

    def check(name, actual, expected):
        error = abs(float(actual) - float(expected))
        checks.append({'metric': name, 'fresh': float(actual), 'reference': float(expected), 'absolute_error': error, 'within_tolerance': error <= TOLERANCE})
    pmap = {(r['model'], r['comparator']): r for r in results['primary']}
    for row in reference['Table_4_primary_contrasts.csv']:
        r = pmap[row['Model'], row['Comparator']]
        for key, col in [('AUROC_difference', 'Difference_pp'), ('adjusted_one_sided_lower_bound', 'Adjusted_lower_pp')]:
            check(f"{row['Model']}:{row['Comparator']}:{key}", r[key], float(row[col]) / 100)
        check(f"{row['Model']}:{row['Comparator']}:CI low", r['descriptive_95_interval'][0], float(row['Descriptive_95_lower_pp']) / 100)
        check(f"{row['Model']}:{row['Comparator']}:CI high", r['descriptive_95_interval'][1], float(row['Descriptive_95_upper_pp']) / 100)
        assert r['primary_success'] == (r['adjusted_one_sided_lower_bound'] > 0)
    display = {'Surface': 'surface', 'TF-IDF': 'TFIDF', 'Generic': 'generic', 'Rhetorical': 'rhetorical', 'PCA': 'PCA', 'Random median': 'random_median', 'Lexical-generic': 'lexical_generic', 'Lexical-generic + R': 'lexical_generic_plus_rhetorical', 'Generic + R': 'generic_plus_rhetorical', 'Generic + PCA': 'generic_plus_PCA'}
    for j in range(8):
        display[f'Random {j + 1}'] = f'random_{j:02d}'
    experiment = {'FalseQA': 'CREPE_to_FalseQA_confirmation', 'AVeriTeC': 'AVeriTeC_reserved_evaluation', 'BuzzfeedUSE': 'BuzzfeedUSE_reserved_evaluation'}
    hm = {(r['model'], r['experiment']): r for r in results['heldout']}
    for table, field in [('Table_A1_complete_auc.csv', 'AUROC'), ('Table_A2_complete_ap.csv', 'average_precision')]:
        for row in reference[table]:
            system = display[row['System']]
            for dataset, xp in experiment.items():
                for model in ('Qwen', 'Llama'):
                    vals = hm[model, xp][field]
                    actual = float(np.median([vals[f'random_{j:02d}'] for j in range(8)])) if system == 'random_median' and system not in vals else vals[system]
                    check(f'{table}:{dataset}:{model}:{system}', actual, row[f'{dataset}_{model}'])
    devmap = {(r['model'], r['experiment']): r for r in results['development']}
    for row in reference['Table_5_veracity_development.csv']:
        r = devmap[row['Model'], row['Evaluation']]
        for label in ('TF-IDF', 'Random median', 'PCA', 'Generic', 'Rhetorical'):
            check(f"development:{row['Model']}:{row['Evaluation']}:{label}", r['mean_fold_AUROC'][display[label]], row[label])
    for kind, keys in [('layers', ('model', 'direction', 'layer_index', 'pooling')), ('learning', ('model', 'direction', 'training_records', 'repeat'))]:
        lookup = {tuple((r[k] for k in keys)): r for r in results[kind]}
        for ref in REFERENCE_VALUES[kind]:
            key = tuple((ref[k] for k in keys))
            observed = lookup[key]
            for system in ('generic', 'rhetorical', 'PCA', *[f'random_{i:02d}' for i in range(8)], 'random_median'):
                check(f'{kind}:{key}:{system}', observed[system], ref[system])
    decisions = [{'model': r['Model'], 'comparator': r['Comparator'], 'reference': r['Criterion'] == 'Met', 'fresh': pmap[r['Model'], r['Comparator']]['primary_success']} for r in reference['Table_4_primary_contrasts.csv']]
    report = {'scope': 'Development, held-out and reciprocal transfer fits with primary uncertainty', 'numeric_tolerance': TOLERANCE, 'checked': len(checks), 'within_tolerance': sum((r['within_tolerance'] for r in checks)), 'decision_matches': sum((r['reference'] == r['fresh'] for r in decisions)), 'primary_joint_success': results['primary_joint_success'], 'all_checked_values_match': all((r['within_tolerance'] for r in checks)) and all((r['reference'] == r['fresh'] for r in decisions)), 'checks': checks, 'decisions': decisions, 'full_experiment_reproduced': False, 'reason_full_experiment_not_claimed': 'Probe fitting, upstream data qualification, synthetic distributions and intervention analyses require separate original inputs.'}
    atomic_json(run / 'fresh_reference_comparison.json', report)
    return report

def publication_outputs(results, run):
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve, precision_recall_curve
    out = run / 'fresh_publication_assets'
    out.mkdir(parents=True, exist_ok=True)

    def table(name, rows):
        fields = list(dict.fromkeys((k for r in rows for k in r)))
        with (out / name).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    def figure(fig, name):
        fig.tight_layout()
        fig.savefig(out / (name + '.png'), dpi=220)
        fig.savefig(out / (name + '.svg'))
        plt.close(fig)
    table('primary_contrasts.csv', results['primary'])
    table('layer_view_results.csv', results['layers'])
    table('learning_curve_all_repeats.csv', results['learning'])
    table('heldout_metrics.csv', [{'model': r['model'], 'experiment': r['experiment'], 'system': s, 'AUROC': v, 'AP': r['average_precision'].get(s)} for r in results['heldout'] for s, v in r['AUROC'].items()])
    table('development_metrics.csv', [{'model': r['model'], 'experiment': r['experiment'], 'system': s, 'mean_fold_AUROC': v, 'mean_fold_AP': r['mean_fold_average_precision'].get(s)} for r in results['development'] for s, v in r['mean_fold_AUROC'].items()])
    primary = results['primary']
    fig, ax = plt.subplots(figsize=(8, 3.5))
    for i, r in enumerate(primary):
        a, b = r['descriptive_95_interval']
        v = r['AUROC_difference']
        ax.errorbar(100 * v, i, xerr=[[100 * (v - a)], [100 * (b - v)]], fmt='o')
        ax.plot(100 * r['adjusted_one_sided_lower_bound'], i, marker='|', color='black')
    ax.set_yticks(range(len(primary)), [r['model'] + ' vs ' + r['comparator'] for r in primary])
    ax.axvline(0, color='gray', linestyle='--')
    ax.set_xlabel('AUROC difference (percentage points)')
    figure(fig, 'primary_contrasts_fresh')
    for r in results['heldout_predictions']:
        y = np.asarray(r['labels'])
        tag = r['model'] + '_' + r['experiment']
        for kind in ('ROC', 'PR'):
            fig, ax = plt.subplots(figsize=(6, 4))
            for system in ('surface', 'TFIDF', 'generic', 'rhetorical', 'PCA', 'generic_plus_rhetorical'):
                scores = r['systems'][system]['scores']
                if kind == 'ROC':
                    x, yv, _ = roc_curve(y, scores)
                    ax.set_xlabel('False-positive rate')
                    ax.set_ylabel('True-positive rate')
                else:
                    yv, x, _ = precision_recall_curve(y, scores)
                    ax.set_xlabel('Recall')
                    ax.set_ylabel('Precision')
                ax.plot(x, yv, label=system)
            ax.legend(fontsize=7)
            figure(fig, tag + '_' + kind)
    for name in ('Qwen', 'Llama'):
        for direction in REFERENCE_PLAN['development_panels']:
            fig, ax = plt.subplots(figsize=(6, 4))
            rr = [r for r in results['learning'] if r['model'] == name and r['direction'] == direction]
            sizes = sorted({r['training_records'] for r in rr})
            for sysname in ('generic', 'rhetorical', 'PCA', 'random_median'):
                vals = [[r[sysname] for r in rr if r['training_records'] == size] for size in sizes]
                ax.errorbar(sizes, [np.mean(v) for v in vals], yerr=[np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals], marker='o', label=sysname)
            ax.set_xlabel('Development training records')
            ax.set_ylabel('AUROC')
            ax.legend(fontsize=8)
            figure(fig, name + '_' + direction + '_learning')
    print('Fresh tables and figures:', out, flush=True)

def selftest():
    import numpy as np
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(123)
    probes = []
    for model, layers in [('Qwen', [9, 18, 27]), ('Llama', [8, 16, 24])]:
        for layer in layers:
            for view in ('last', 'mean', 'last5', 'last10'):
                for _ in range(6):
                    probes.append({'model': model, 'layer': layer, 'pooling': view, 'w': rng.normal(size=4096).tolist()})
    with tempfile.TemporaryDirectory() as tmp:
        ns = scientific_namespace(Path(tmp), 'synthetic_test', probes)
        add_original_functions(ns, HELDOUT_SOURCE, {'weighted_auc', 'bootstrap_weights'})
        y = np.array([0, 1, 0, 1, 0, 1])
        s = np.array([0.1, 0.3, 0.3, 0.8, 0.5, 0.5])
        w = np.array([[1, 2, 3, 1, 2, 4]])
        assert np.allclose(ns['weighted_auc'](s, y, w), roc_auc_score(y, s, sample_weight=w[0]), atol=1e-12)
        arr = rng.normal(size=(16, 3, 4, 4096)).astype(np.float32)
        labels = np.array([0, 1] * 8)
        text = ['shared sample negative class' if i % 2 == 0 else 'shared sample positive class' for i in range(16)]
        result = ns['fit_split']('Qwen', 'test', 'synthetic_unit_test', arr, text, labels, 12, [str(i) for i in range(4)], [str(i) for i in range(4)], ns['fixed_bases']('Qwen'))
        assert len(result['systems']) == 17 and all((np.isfinite(r['scores']).all() for r in result['systems'].values()))
        again = ns['fit_split']('Qwen', 'test', 'synthetic_unit_test', arr, text, labels, 12, [str(i) for i in range(4)], [str(i) for i in range(4)], ns['fixed_bases']('Qwen'))
        assert again == result
        ns['all_results'] = [result]
        ns['BOOTSTRAPS'] = 24
        ns['emit'] = lambda *args: None
        run_original_summary(DEVELOPMENT_SOURCE, ns)
        assert len(ns['summaries']) == 1
        q = scientific_namespace(Path(tmp) / 'heldout', 'synthetic_test', probes)
        q['BOOTSTRAPS'] = 24
        q['emit'] = lambda *args: None
        q['results'] = [{**result, 'model': name, 'experiment': xp} for name in ('Qwen', 'Llama') for xp in ('CREPE_to_FalseQA_confirmation', 'AVeriTeC_reserved_evaluation', 'BuzzfeedUSE_reserved_evaluation')]
        run_original_summary(HELDOUT_SOURCE, q)
        assert len(q['summaries']) == 6 and len(q['primary_results']) == 4
        e = scientific_namespace(Path(tmp) / 'transfer', 'synthetic_test', probes)
        add_original_functions(e, TRANSFER_SOURCE, {'sha', 'digest', 'load', 'encoded', 'atomic', 'fixed', 'save', 'close', 'one_view_kernels', 'fit_checkpoint', 'auc_values', 'sample_indices'})
        e.update(CHECKPOINTS=Path(tmp) / 'transfer' / 'checkpoints', new_fits=0, reused_fits=0, SAMPLING_SEED=20261227, SYSTEMS=['generic', 'rhetorical', 'PCA', *[f'random_{i:02d}' for i in range(8)]])
        for direction, panel in REFERENCE_PLAN['development_panels'].items():
            for subset in REFERENCE_PLAN['training_subsets'][direction]:
                assert e['sample_indices'](panel['train'], subset['size'], subset['repeat'], direction) == subset['indices']
        rows = [{'key': str(i), 'label': int(v)} for i, v in enumerate(labels)]
        bases = e['fixed_bases']('Qwen')
        test = e['fit_checkpoint']('Qwen', 'synthetic', 'view', rows[:12], rows[12:], lambda: e['one_view_kernels'](arr, 12, 'Qwen', 0, 0, bases))
        assert len(test['systems']) == 11
        test2 = e['fit_checkpoint']('Qwen', 'synthetic', 'learning', rows[:12], rows[12:], lambda: e['representation_kernels'](arr, 12, bases, 'Qwen'))
        assert len(test2['systems']) == 11
        assert e['new_fits'] == 22 and len(e['auc_values'](test2)) == 12
    print('PASS: classifier and checkpoint, development and held-out summaries, weighted AUROC, transfer refit helpers and all 32 sampling designs. Synthetic test only.')

def run_fresh():
    assert MODE in {'fresh', 'preflight', 'selftest'}
    if MODE == 'selftest':
        selftest()
        return
    d = {'runtime': load_json(PACKAGE / 'data/runtime.json')}
    installed, mismatches = environment_check(d)
    BASE.mkdir(parents=True, exist_ok=True)
    atomic_json(BASE / 'environment_preflight.json', {'installed': installed, 'mismatches': mismatches, 'expected': d['runtime']})
    if MODE == 'preflight':
        print('Preflight only. Environment mismatches:', json.dumps(mismatches, indent=2))
        return
    assert not mismatches or os.environ.get('RSK_ALLOW_RUNTIME_DRIFT') == 'YES', f'Runtime mismatch. See environment_preflight.json. Match recorded versions or explicitly allow a labelled portability test: {mismatches}'
    import torch
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported() and (torch.cuda.mem_get_info()[0] / 2 ** 30 >= 19), 'CUDA BF16 GPU with >=19 GiB free required.'
    d = reconstruct_input_design(DATA_DIRECTORY, ASSET_DIRECTORY)
    import fcntl
    runtime = {'packages': installed, 'python': platform.python_version(), 'torch_cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0), 'runtime_drift': bool(mismatches), 'tolerance': TOLERANCE}
    identity = hash_bytes(stable_json({'seed_archive': input_identity(), 'source_hashes': ORIGINAL_SHA, 'wrapper_sha256': sha_file(Path(__file__)), 'runtime': runtime}))
    run = BASE / 'runs' / identity
    run.mkdir(parents=True, exist_ok=True)
    with (run / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipt = run / 'run_identity.json'
        value = {'identity': identity, 'runtime': runtime, 'seed_sha256': input_identity(), 'scope': 'fresh core prediction fitting'}
        if receipt.exists():
            assert load_json(receipt) == value
        else:
            atomic_json(receipt, value)
        snapshots = acquire_models(d)
        unique = materialise_activations(d, snapshots, run, identity)
        results = fresh_fit(d, run, identity)
        atomic_json(run / 'fresh_results.json', results)
        report = verify_fresh(results, run)
        publication_outputs(results, run)
        compact = {'status': 'core_numeric_reproduction_matched' if report['all_checked_values_match'] else 'core_numeric_reproduction_differs', 'checks': report['checked'], 'matched': report['within_tolerance'], 'primary_decision_matches': report['decision_matches'], 'fresh_unique_input_texts_per_model': unique, 'fits': results['fit_counts'], 'runtime_drift': bool(mismatches), 'full_experiment_reproduced': False, 'results_directory': str(run)}
        atomic_json(run / 'completion_report.json', compact)
        print(json.dumps(compact, indent=2), flush=True)
        print('CORE_REPRODUCTION_COMPLETED', flush=True)
        if not report['all_checked_values_match']:
            raise RuntimeError('Fresh results differ from reference; inspect comparison report. No thresholds or reference values changed.')
from pathlib import Path
import argparse, hashlib, json
from collections import Counter
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score
ROOT = Path(__file__).resolve().parent
STAT = ROOT / 'results/statistical'
RECON = ROOT / 'results/reconstruction'
FAMILIES = ('metric_contrasts', 'cross_task_interactions', 'directional_interactions', 'pair_complementarity', 'domain_contrasts', 'individual_domains')

def read(path):
    return pd.read_csv(path, float_precision='round_trip')

def equal(a, b):
    return bool(np.isclose(a, b, atol=1e-10, rtol=1e-08, equal_nan=True))

def need(condition, detail):
    if not condition:
        raise AssertionError(detail)

def holm(values):
    p = np.asarray(values, dtype=float)
    order = np.argsort(p, kind='stable')
    out = np.empty_like(p)
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out

def top_precision(y, scores):
    k = int(np.ceil(len(y) * 0.1))
    threshold = np.sort(scores)[-k]
    above = scores > threshold
    ties = scores == threshold
    return (y[above].sum() + (k - above.sum()) * y[ties].mean()) / k

def metrics(y, s):
    return {'AUROC': roc_auc_score(y, s), 'average_precision': average_precision_score(y, s), 'partial_AUROC_FPR_0.10': roc_auc_score(y, s, max_fpr=0.1), 'precision_top_10_percent': top_precision(y, s)}

def scores_from_checkpoint(d):
    y = np.asarray(d['labels'], dtype=int)
    need(len(y) == len(d['evaluation_record_keys']) == 256, 'transfer panel length')
    return {k: metrics(y, np.asarray(v['scores'], dtype=float)) for k, v in d['systems'].items()}

def verify_transfer():
    lookup = {}
    count = 0
    for path in sorted((ROOT / 'results/transfer_predictions').rglob('*.json')):
        d = json.loads(path.read_text())
        calculated = scores_from_checkpoint(d)
        for system, m in calculated.items():
            for metric in ('AUROC', 'average_precision'):
                need(equal(m[metric], d['systems'][system][metric]), (path.name, system, metric))
                count += 1
        lookup[d['model'], d['direction'], d['configuration']] = calculated
    need(len(lookup) == 112, 'Expected 112 checkpoints')
    reference = read(RECON / 'independent_prediction_metrics.csv')
    reference = reference[reference.population.isin(('CREPE_to_FalseQA', 'FalseQA_to_CREPE'))]
    for r in reference.itertuples():
        need(equal(lookup[r.model, r.population, 'learning-256-0'][r.system][r.metric], r.independent_value), r)
    for r in read(STAT / 'directional_consistency.csv').itertuples():
        f = lookup[r.model, r.direction_forward, r.checkpoint]
        b = lookup[r.model, r.direction_reverse, r.checkpoint]
        effect = f[r.system]['AUROC'] - f[r.comparator]['AUROC'] - (b[r.system]['AUROC'] - b[r.comparator]['AUROC'])
        need(equal(effect, r.interaction), r)
    return {'checkpoints': len(lookup), 'stored_AUROC_AP_values_recomputed': count, 'reciprocal_full_size_metrics_recomputed': len(reference), 'matched_directional_interactions_recomputed': 64}

def verify_heldout():
    records = {}
    values = {}
    reference = read(RECON / 'independent_prediction_metrics.csv')
    held = reference[reference.population.isin(('FalseQA', 'AVeriTeC', 'BuzzfeedUSE'))]
    for path in sorted((ROOT / 'results/heldout_predictions').rglob('*.json')):
        d = json.loads(path.read_text())
        pop, model = (d['population'], d['model'])
        y = np.asarray(d['labels'], dtype=int)
        need(len(y) == len(d['groups']) == len(d['source_domain_proxy']) == len(d['evaluation_record_keys']), path)
        need(len(set(d['evaluation_record_keys'])) == len(y), path)
        need(set(y) == {0, 1}, path)
        scores = {k: np.asarray(v['scores'], dtype=float) for k, v in d['systems'].items()}
        for system, score in scores.items():
            need(len(score) == len(y) and np.isfinite(score).all(), (path, system))
            for metric, v in metrics(y, score).items():
                values[pop, model, system, metric] = v
                if metric in ('AUROC', 'average_precision'):
                    need(equal(v, d['systems'][system][metric]), (path, system, metric))
        records[pop, model] = (d, y, scores)
    need(len(records) == 6 and len(held) == len(values) == 408, 'heldout metric coverage')
    for r in held.itertuples():
        need(equal(values[r.population, r.model, r.system, r.metric], r.independent_value), r)
    for pop in ('FalseQA', 'AVeriTeC', 'BuzzfeedUSE'):
        a = records[pop, 'Qwen'][0]
        b = records[pop, 'Llama'][0]
        for field in ('evaluation_record_keys', 'groups', 'labels', 'source_domain_proxy'):
            need(a[field] == b[field], (pop, field))
    return (records, values)

def verify_pairs_and_domains(records):
    pair = read(STAT / 'pair_complementarity.csv')
    p = []
    for r in pair.itertuples():
        d, y, scores = records['FalseQA', r.model]
        groups = np.asarray(d['groups'])
        pos = []
        neg = []
        for g in dict.fromkeys(groups):
            i = np.flatnonzero(groups == g)
            need(len(i) == 2 and sorted(y[i]) == [0, 1], g)
            pos.append(i[y[i] == 1][0])
            neg.append(i[y[i] == 0][0])
        need(len(pos) == r.candidate_pairs == 683, r)
        a = np.sign(scores[r.system][pos] - scores[r.system][neg])
        b = np.sign(scores[r.comparator][pos] - scores[r.comparator][neg])
        n10 = int(np.sum((a == 1) & (b != 1)))
        n01 = int(np.sum((b == 1) & (a != 1)))
        v = binomtest(n10, n10 + n01, 0.5).pvalue if n10 + n01 else 1.0
        need(equal(np.mean((a - b) / 2), r.estimate) and n10 == r.target_only_strict_win and (n01 == r.comparator_only_strict_win), r)
        need(np.sum(a == 0) == r.target_ties and np.sum(b == 0) == r.comparator_ties and equal(v, r.mcnemar_p), r)
        p.append(v)
    need(np.allclose(holm(p), pair.mcnemar_p_holm, atol=1e-10, rtol=1e-08), 'McNemar adjusted p')
    cache = {}

    def domains_for(r):
        key = (r.dataset, r.model, r.system, r.comparator)
        if key not in cache:
            d, y, scores = records[r.dataset, r.model]
            domains = np.asarray([str(x or '') for x in d['source_domain_proxy']])
            keep = np.asarray([bool(x) and x.casefold() != '<missing>' for x in domains])
            domains = domains[keep]
            y = y[keep]
            a = scores[r.system][keep]
            b = scores[r.comparator][keep]
            estimates = {}
            counts = []
            for domain in sorted(set(domains)):
                idx = domains == domain
                yy = y[idx]
                pos = yy.sum()
                neg = len(yy) - pos
                if pos and neg:
                    estimates[domain] = roc_auc_score(yy, a[idx]) - roc_auc_score(yy, b[idx])
                    counts.append(pos * neg)
            need(len(estimates) == r.eligible_domains and len(y) == r.known_domain_records, r)
            eq = np.mean(list(estimates.values()))
            wt = np.average(list(estimates.values()), weights=counts)
            pooled = roc_auc_score(y, a) - roc_auc_score(y, b)
            cache[key] = (estimates, {'equal': eq, 'weighted': wt, 'equal_minus_pooled': eq - pooled, 'weighted_minus_pooled': wt - pooled})
        return cache[key]
    counts = {}
    for family in ('domain_contrasts', 'individual_domains'):
        rows = read(STAT / (family + '.csv'))
        for r in rows.itertuples():
            local, overall = domains_for(r)
            value = overall[r.estimand] if family == 'domain_contrasts' else local[r.domain]
            need(equal(value, r.estimate), r)
        counts[family] = len(rows)
    need(counts == {'domain_contrasts': 64, 'individual_domains': 168}, counts)
    return {'candidate_pair_comparisons_from_scores': len(pair), 'domain_point_estimates_from_scores': counts}

def verify_saved_metric_arithmetic(heldout_values):
    data = read(RECON / 'independent_prediction_metrics.csv')
    values = {(r.population, r.model, r.system, r.metric): r.independent_value for r in data.itertuples()}
    values.update(heldout_values)

    def get(pop, model, system, metric):
        if system == 'random_median':
            return np.median([values[pop, model, f'random_{i:02d}', metric] for i in range(8)])
        return values[pop, model, system, metric]

    def diff(pop, model, s, c, m):
        return get(pop, model, s, m) - get(pop, model, c, m)
    count = 0
    for r in read(STAT / 'metric_contrasts.csv').itertuples():
        need(equal(diff(r.population, r.model, r.system, r.comparator, r.metric), r.estimate), r)
        count += 1
    ic = 0
    for family in ('cross_task_interactions', 'directional_interactions'):
        for r in read(STAT / (family + '.csv')).itertuples():
            a = diff(r.population_A, r.model, r.system, r.comparator, r.metric)
            b = diff(r.population_B, r.model, r.system, r.comparator, r.metric)
            need(equal(a, r.advantage_A) and equal(b, r.advantage_B) and equal(a - b, r.estimate), r)
            ic += 1
    pair = read(STAT / 'pair_complementarity.csv')
    p = []
    for r in pair.itertuples():
        n = r.target_only_strict_win + r.comparator_only_strict_win
        v = binomtest(r.target_only_strict_win, n, 0.5).pvalue if n else 1.0
        need(equal(v, r.mcnemar_p), r)
        p.append(v)
    need(np.allclose(holm(p), pair.mcnemar_p_holm, atol=1e-10, rtol=1e-08), 'McNemar adjusted p')
    primary = json.loads((ROOT / 'protocol/primary_decision.json').read_text())
    for r in primary['comparisons']:
        need(r['primary_success'] == (r['adjusted_one_sided_lower_bound'] > 0), r)
        need(r['one_sided_alpha'] == 0.0125, r)
    need(not primary['primary_joint_success'] and (not all((r['primary_success'] for r in primary['comparisons']))), 'joint primary criterion')
    return {'metric_contrasts_checked_from_saved_metrics': count, 'interaction_estimates_checked_from_saved_metrics': ic, 'exact_pair_tests_from_saved_discordant_counts': len(pair), 'primary_joint_success': False, 'heldout_metric_source': 'six authenticated held-out score records'}

def verify_distributions(path):
    counts = Counter()
    mde = read(STAT / 'corrected_sensitivity.csv')
    mde_count = 0
    observed_keys = set()
    with np.load(path, allow_pickle=False) as b:
        need(len(b.files) == 388, 'distribution count')
        for family in FAMILIES:
            data = read(STAT / (family + '.csv'))
            rawp = []
            valid = []
            for r in data.itertuples():
                key = r.bootstrap_key
                need(key not in observed_keys, key)
                observed_keys.add(key)
                raw = b[key]
                need(raw.shape == (100000,), key)
                d = raw[np.isfinite(raw)]
                fraction = len(d) / len(raw)
                status = 'INSUFFICIENT_VALID_REPLICATES' if fraction < 0.95 else 'DEGENERATE_DISTRIBUTION' if len(d) < 2 or np.std(d) <= 1e-12 else 'ESTIMABLE'
                ok = status == 'ESTIMABLE'
                lo, hi = np.quantile(d, [0.025, 0.975]) if ok else (np.nan, np.nan)
                se = np.std(d, ddof=1) if ok else np.nan
                p = (1 + np.count_nonzero(np.abs(d - float(r.estimate)) >= abs(float(r.estimate)))) / (len(d) + 1) if ok else np.nan
                need(len(d) == r.valid_replicates and equal(fraction, r.valid_fraction) and (status == r.status), key)
                for x, y in ((lo, r.lower_95), (hi, r.upper_95), (se, r.bootstrap_SE), (p, r.p_raw)):
                    need(equal(x, y), (key, x, y))
                rawp.append(p if ok else 1.0)
                valid.append(ok)
                sub = mde[mde.bootstrap_key == key]
                need(len(sub) == 2, (key, 'sensitivity count'))
                if ok:
                    noise = np.sort(d - d.mean())
                    alpha = 0.05 / len(data)
                    crit = np.quantile(np.abs(noise), 1 - alpha)
                    effects = np.arange(0, 0.30001, 0.001)
                    powers = (np.searchsorted(noise, -crit - effects, side='left') + len(noise) - np.searchsorted(noise, crit - effects, side='right')) / len(noise)
                for e in sub.itertuples():
                    if not ok:
                        mstatus = status
                        value = np.nan
                    else:
                        need(equal(alpha, e.planning_alpha), key)
                        hits = np.flatnonzero(powers >= e.target_power)
                        mstatus = 'ESTIMATED' if len(hits) else 'EXCEEDS_30_PP_SEARCH_RANGE'
                        value = 100 * effects[hits[0]] if len(hits) else np.nan
                    need(mstatus == e.status and equal(value, e.minimum_detectable_effect_pp), (key, e.target_power))
                    mde_count += 1
            adj = holm(rawp)
            for i, r in enumerate(data.itertuples()):
                p = adj[i] if valid[i] else np.nan
                need(equal(p, r.p_holm), (r.bootstrap_key, p, r.p_holm))
                state = 'RETROSPECTIVE_SUPPORT' if valid[i] and p < 0.05 else 'NOT_STATISTICALLY_RESOLVED' if valid[i] else r.status
                need(state == r.statistical_status, (r.bootstrap_key, state, r.statistical_status))
                counts['supported' if state == 'RETROSPECTIVE_SUPPORT' else 'unresolved' if valid[i] else 'non_estimable'] += 1
        need(observed_keys == set(b.files), 'unused distribution')
    need(counts == {'supported': 39, 'unresolved': 200, 'non_estimable': 149}, counts)
    need(mde_count == 776, mde_count)
    return {'final_distributions_recomputed': len(observed_keys), 'replicates_per_distribution': 100000, 'conditional_sensitivity_estimates_recomputed': mde_count, 'classification_counts': dict(counts)}

def development__sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()

def development__digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def development__norm(text):
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())

def development__load(path):
    return json.loads(path.read_text(encoding='utf-8'))

def development__data_bytes(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')

def development__atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_bytes(data)
    os.replace(tmp, path)

def development__fixed(path, data):
    if path.exists():
        assert path.read_bytes() == data, str(path)
    else:
        atomic(path, data)

def development__save(name, value):
    path = RUN / name
    fixed(path, data_bytes(value))
    return path

def development__emit(title, value):
    print('\n=====', title, '=====')
    print(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), flush=True)

def development__token_count(tokenizer, text):
    return len(tokenizer.encode(text, add_special_tokens=True))

def development__normalise_rows(x):
    x = np.asarray(x, dtype=np.float32)
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(lengths, 1e-12)

def development__normalise_kernel(kernel, train_size):
    kernel = np.asarray(kernel, dtype=np.float64)
    row_mean = kernel[:, :train_size].mean(axis=1)
    grand_mean = kernel[:train_size, :train_size].mean()
    centered = kernel - row_mean[:, None] - row_mean[None, :] + grand_mean
    scale = np.mean(np.diag(centered)[:train_size])
    if scale <= 1e-12:
        return np.zeros_like(centered)
    return centered / scale

def development__feature_kernel(x, train_size):
    return normalise_kernel(np.asarray(x) @ np.asarray(x).T, train_size)

def development__surface(text):
    words = text.split()
    n = max(1, len(text))
    return [np.log1p(len(text)), np.log1p(len(words)), text.count('?'), text.count('!'), text.count(','), text.count('.'), text.count('"'), sum((ch.isupper() for ch in text)) / n, sum((ch.isdigit() for ch in text)) / n, len(set((word.casefold() for word in words))) / max(1, len(words))]

def development__lexical_kernels(text, train_size):
    surface_x = np.asarray([surface(t) for t in text])
    scaler = StandardScaler().fit(surface_x[:train_size])
    surface_k = feature_kernel(scaler.transform(surface_x), train_size)
    lexical = []
    for analyzer, ngrams in [('word', (1, 2)), ('char', (3, 5))]:
        vectorizer = TfidfVectorizer(analyzer=analyzer, ngram_range=ngrams, min_df=2, max_features=30000, sublinear_tf=True, dtype=np.float64)
        vectorizer.fit(text[:train_size])
        x = vectorizer.transform(text)
        lexical.append(normalise_kernel((x @ x.T).toarray(), train_size))
    return (surface_k, np.mean(lexical, axis=0))

def development__fixed_bases(name):
    result = {}
    for li, layer in enumerate(LAYERS[name]):
        for vi, view in enumerate(VIEWS):
            selected = [row for row in probe_parameters if row['model'] == name and int(row['layer']) == layer and (row['pooling'] == view)]
            assert len(selected) == 6, (name, layer, view, len(selected))
            weights = np.asarray([row['w'] for row in selected], dtype=np.float64)
            assert weights.shape == (6, 4096)
            _, singular, vt = np.linalg.svd(weights, full_matrices=False)
            assert singular[-1] > singular[0] * 1e-10
            result[li, vi] = vt.T.astype(np.float32)
    return result

def development__representation_kernels(arrays, train_size, bases, name):
    n = len(arrays)
    systems = {key: np.zeros((n, n), dtype=np.float64) for key in ('generic', 'rhetorical', 'PCA', *[f'random_{i:02d}' for i in range(8)])}
    for li in range(3):
        for vi in range(4):
            x = normalise_rows(arrays[:, li, vi, :])
            systems['generic'] += feature_kernel(x, train_size) / 12
            systems['rhetorical'] += feature_kernel(x @ bases[li, vi], train_size) / 12
            pca = PCA(n_components=RANK, svd_solver='randomized', random_state=SEED + li * 4 + vi)
            pca.fit(x[:train_size])
            systems['PCA'] += feature_kernel(pca.transform(x), train_size) / 12
            for j in range(8):
                random_seed = int(digest(f'{SEED}|{name}|{li}|{vi}|{j}')[:8], 16)
                rng = np.random.default_rng(random_seed)
                q, _ = np.linalg.qr(rng.normal(size=(4096, RANK)), mode='reduced')
                systems[f'random_{j:02d}'] += feature_kernel(x @ q.astype(np.float32), train_size) / 12
    return systems

def development__fit_split(name, split_id, experiment, arrays, text, labels, train_size, test_keys, test_groups, bases):
    directory = RUN / 'analysis' / name / split_id
    result_path = directory / 'results.json'
    receipt_path = directory / 'receipt.json'
    if receipt_path.exists():
        receipt = load(receipt_path)
        assert receipt['execution_plan_sha256'] == PLAN_HASH
        assert sha(result_path) == receipt['sha256']
        result = load(result_path)
        assert result['test_keys'] == test_keys
        assert result['test_groups'] == test_groups
        assert result['labels'] == labels[train_size:].tolist()
        assert set(result['systems']) == set(SYSTEMS)
        for item in result['systems'].values():
            scores = np.asarray(item['scores'])
            assert len(scores) == len(test_keys)
            assert np.isfinite(scores).all()
            assert abs(roc_auc_score(labels[train_size:], scores) - item['AUROC']) < 1e-12
        print('Reusing:', name, split_id)
        return result
    surface_k, tfidf_k = lexical_kernels(text, train_size)
    kernels = representation_kernels(arrays, train_size, bases, name)
    kernels['surface'] = surface_k
    kernels['TFIDF'] = tfidf_k
    kernels['lexical_generic'] = (surface_k + tfidf_k + kernels['generic']) / 3
    kernels['lexical_generic_plus_rhetorical'] = kernels['lexical_generic'] + 0.25 * kernels['rhetorical']
    kernels['generic_plus_rhetorical'] = kernels['generic'] + 0.25 * kernels['rhetorical']
    kernels['generic_plus_PCA'] = kernels['generic'] + 0.25 * kernels['PCA']
    assert set(kernels) == set(SYSTEMS)
    result = {'model': name, 'split_id': split_id, 'experiment': experiment, 'train_records': train_size, 'test_keys': test_keys, 'test_groups': test_groups, 'labels': labels[train_size:].tolist(), 'systems': {}}
    for system in SYSTEMS:
        kernel = kernels[system]
        classifier = SVC(kernel='precomputed', C=1.0, class_weight='balanced', tol=1e-05, max_iter=-1)
        classifier.fit(kernel[:train_size, :train_size], labels[:train_size])
        assert classifier.fit_status_ == 0
        scores = classifier.decision_function(kernel[train_size:, :train_size])
        assert np.isfinite(scores).all()
        y = labels[train_size:]
        result['systems'][system] = {'AUROC': float(roc_auc_score(y, scores)), 'average_precision': float(average_precision_score(y, scores)), 'scores': scores.tolist()}
    fixed(result_path, data_bytes(result))
    fixed(receipt_path, data_bytes({'execution_plan_sha256': PLAN_HASH, 'sha256': sha(result_path), 'completed_classifier_fits': len(SYSTEMS)}))
    print('Completed:', name, split_id, 'systems:', len(SYSTEMS), flush=True)
    return result

def development__bootstrap_weights(y, groups, seed):
    group_indices = defaultdict(list)
    for i, group in enumerate(groups):
        group_indices[group].append(i)
    strata = defaultdict(list)
    for group, indices in group_indices.items():
        labels = tuple(sorted(set(y[indices].tolist())))
        strata[labels].append(indices)
    rng = np.random.default_rng(seed)
    weights = np.zeros((BOOTSTRAPS, len(y)), dtype=np.int32)
    for local in strata.values():
        count = len(local)
        draws = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAPS)
        for j, indices in enumerate(local):
            weights[:, indices] = draws[:, j, None]
    return weights

def development__auc_draws(scores, y, weights):
    p = np.flatnonzero(y == 1)
    n = np.flatnonzero(y == 0)
    comparison = scores[p, None] - scores[None, n]
    wins = (comparison > 0).astype(float) + 0.5 * (comparison == 0)
    output = np.empty(BOOTSTRAPS)
    for start in range(0, BOOTSTRAPS, 64):
        stop = min(start + 64, BOOTSTRAPS)
        wp = weights[start:stop, p]
        wn = weights[start:stop, n]
        denominator = wp.sum(axis=1) * wn.sum(axis=1)
        assert np.all(denominator > 0)
        output[start:stop] = (wp @ wins * wn).sum(axis=1) / denominator
    return output

def distribution_reference__norm(text):
    return re.sub('\\s+', ' ', unicodedata.normalize('NFKC', text).casefold()).strip()

def distribution_reference__qmark(text):
    return int('?' in text or '？' in text)

def distribution_reference__eligible_text(text):
    key = digest_text(text)
    if key not in eligibility_cache:
        eligibility_cache[key] = all((0 < len(tokenizers[name](text, add_special_tokens=True, truncation=False)['input_ids']) <= contexts[name]['max_tokens'] for name in NAMES))
    return eligibility_cache[key]

def distribution_reference__selection_key(corpus_id, panel, row_index):
    return digest_text(f'{SEED}|{corpus_id}|{panel}|{row_index}')

def distribution_reference__fixed_directions(name):
    base = PREVIOUS / 'models' / name
    manifest = load(base / 'direction_manifest.json')
    weights = np.load(base / 'direction_weights.npy', allow_pickle=False)
    assert len(manifest) == 168
    assert weights.shape == (168, 4096)
    assert np.isfinite(weights).all()
    directions = [{**row, 'w': weights[i]} for i, row in enumerate(manifest)]
    frozen = {row['probe_id']: row for row in all_probes if row['model'] == name}
    assert len(frozen) == 72
    for row in directions[:72]:
        assert row['type'] == 'frozen_rhetorical_probe'
        original = frozen[row['id']]
        assert np.array_equal(row['w'], np.asarray(original['w'], dtype=np.float64))
        assert float(row['b']) == float(original['b'])
        assert row['layer'] == original['layer']
        assert row['view'] == original['pooling']
    assert all((row['type'] == 'random_direction' for row in directions[72:]))
    source = np.load(base / 'source_scores.npy', allow_pickle=False)
    assert source.shape == (467, 168)
    assert np.isfinite(source).all()
    mean = source.mean(axis=0)
    scale = source.std(axis=0)
    assert np.all(scale > 1e-12)
    return (directions, mean, scale)

def distribution_reference__reference_weights(label, question_fraction):
    weights = np.zeros(512, dtype=np.float64)
    for flag, fraction in [(0, 1 - question_fraction), (1, question_fraction)]:
        mask = (reference_label == label) & (reference_qmark == flag)
        assert int(mask.sum()) == 128
        weights[mask] = fraction / 128
    assert np.isclose(weights.sum(), 1.0)
    assert np.all(weights >= 0)
    return weights

def distribution_reference__normalised_view_centroids(arrays, indices=None, weights=None):
    result = []
    for li in range(3):
        for vi in range(4):
            x = (arrays[:, li, vi, :] if indices is None else arrays[indices, li, vi, :]).astype(np.float64)
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            assert np.all(norms > 1e-12)
            x /= norms
            centroid = x.mean(axis=0) if weights is None else np.average(x, axis=0, weights=weights)
            result.append(centroid)
    return np.stack(result)

def distribution_reference__centroid_distance(a, b):
    assert a.shape == b.shape == (12, 4096)
    return float(np.linalg.norm(a - b, axis=1).mean())

def distribution_reference__distance_summary(values):
    values = np.asarray(values, dtype=np.float64)
    assert np.isfinite(values).all()
    return {'median': float(np.median(values)), 'minimum': float(values.min()), 'maximum': float(values.max())}

def distribution_reference__analyse_model(name, arrays):
    directions, source_mean, source_sd = fixed_directions(name)
    synthetic_scores = score_matrix(arrays, directions, name)
    assert synthetic_scores.shape == (len(new_rows), 168)
    reference = reference_arrays(name)
    ref_scores = score_matrix(reference, directions, name)
    assert ref_scores.shape == (512, 168)
    old = np.load(EXPANDED / 'models' / name / 'expanded_direction_scores.npy', allow_pickle=False)
    old_indices = [i for i, row in enumerate(expanded_plan['membership']) if row['dataset'] == 'FakeNewsNet']
    assert len(old_indices) == 512
    assert old.shape == (1024, 168)
    assert np.allclose(ref_scores, old[old_indices], rtol=1e-10, atol=1e-09)
    synthetic_z = (synthetic_scores - source_mean) / source_sd
    reference_z = (ref_scores - source_mean) / source_sd
    assert np.isfinite(synthetic_z).all()
    assert np.isfinite(reference_z).all()
    synthetic_ensemble = synthetic_z[:, :72].mean(axis=1)
    reference_ensemble = reference_z[:, :72].mean(axis=1)
    score_hash = write_matrix(name, 'synthetic_direction_scores.npy', synthetic_scores)
    ensemble_hash = write_matrix(name, 'synthetic_ensemble_scores.npy', synthetic_ensemble)
    write_matrix(name, 'reference_direction_scores.npy', ref_scores)
    records = []
    skipped = []
    centroid_cache = {}
    for (cid, panel), rows in sorted(sample_groups.items()):
        count = len(rows)
        unique_count = len({row['normalised_text_sha256'] for row in rows})
        if panel.startswith('question_mark_'):
            if count < 8 or unique_count < 8:
                skipped.append({'corpus_id': cid, 'panel': panel, 'records': count, 'normalised_unique': unique_count, 'reason': 'Insufficient conditional sample'})
                continue
        indices = np.asarray([synthetic_lookup[row['key']] for row in rows])
        question_fraction = float(np.mean([row['question_mark'] for row in rows]))
        centroid = normalised_view_centroids(arrays, indices=indices)
        distances = {}
        for label in (0, 1):
            weights = reference_weights(label, question_fraction)
            cache_key = (label, question_fraction)
            if cache_key not in centroid_cache:
                centroid_cache[cache_key] = normalised_view_centroids(reference, weights=weights)
            ref_centroid = centroid_cache[cache_key]
            per_direction = np.asarray([wasserstein_distance(synthetic_z[indices, j], reference_z[:, j], v_weights=weights) for j in range(168)])
            assert np.isfinite(per_direction).all()
            distances[str(label)] = {'ensemble_Wasserstein': float(wasserstein_distance(synthetic_ensemble[indices], reference_ensemble, v_weights=weights)), 'ensemble_mean_difference': float(synthetic_ensemble[indices].mean() - np.average(reference_ensemble, weights=weights)), 'frozen_direction_Wasserstein': distance_summary(per_direction[:72]), 'random_direction_Wasserstein': distance_summary(per_direction[72:]), 'generic_centroid_distance': centroid_distance(centroid, ref_centroid), 'per_direction_Wasserstein': per_direction.tolist()}
        records.append({'model': name, 'corpus_id': cid, 'generator': rows[0]['generator'], 'condition': rows[0]['condition'], 'corpus_index': rows[0]['corpus_index'], 'panel': panel, 'sample_occurrences': count, 'normalised_unique': unique_count, 'question_mark_fraction': question_fraction, 'mean_word_tokens': float(np.mean([row['word_tokens'] for row in rows])), 'reference_question_mark_mixture_matched': True, 'reference_label_0': distances['0'], 'reference_label_1': distances['1'], 'independent_replicates_assumed': False})
    for report in sample_reports:
        if report['selected'] == 0:
            skipped.append({'corpus_id': report['corpus_id'], 'panel': report['panel'], 'records': 0, 'normalised_unique': 0, 'reason': 'No eligible sampled examples'})
    assert sum((row['panel'] == 'occurrence' for row in records)) == 30
    assert sum((row['panel'] == 'unique_normalised' for row in records)) == 30
    save(f'models/{name}/corpus_distances.json', records)
    save(f'models/{name}/unavailable_conditional_panels.json', skipped)
    by_condition = defaultdict(list)
    for row in records:
        by_condition[row['generator'], row['condition'], row['panel']].append(row)
    summaries = []
    for key, values in sorted(by_condition.items()):
        generator, condition, panel = key
        assert len(values) <= 3
        item = {'generator': generator, 'condition': condition, 'panel': panel, 'corpora_represented': len(values), 'sample_occurrences': sum((row['sample_occurrences'] for row in values))}
        for label in ('0', '1'):
            reference_key = f'reference_label_{label}'
            item[f'reference_label_{label}'] = {metric: distance_summary([row[reference_key][metric] for row in values]) for metric in ('ensemble_Wasserstein', 'ensemble_mean_difference', 'generic_centroid_distance')}
            item[f'reference_label_{label}']['median_frozen_direction_Wasserstein'] = float(np.median([row[reference_key]['frozen_direction_Wasserstein']['median'] for row in values]))
            item[f'reference_label_{label}']['median_random_direction_Wasserstein'] = float(np.median([row[reference_key]['random_direction_Wasserstein']['median'] for row in values]))
        summaries.append(item)
    save(f'models/{name}/condition_summaries.json', summaries)
    emit(name + ' OCCURRENCE AND UNIQUE-TEXT COMPARISONS', [{'generator': row['generator'], 'condition': row['condition'], 'panel': row['panel'], 'corpora': row['corpora_represented'], 'distance_to_label_0_reference': row['reference_label_0']['ensemble_Wasserstein']['median'], 'distance_to_label_1_reference': row['reference_label_1']['ensemble_Wasserstein']['median'], 'generic_distance_to_label_1_reference': row['reference_label_1']['generic_centroid_distance']['median'], 'frozen_direction_distance': row['reference_label_1']['median_frozen_direction_Wasserstein'], 'random_direction_distance': row['reference_label_1']['median_random_direction_Wasserstein']} for row in summaries if row['panel'] in {'occurrence', 'unique_normalised'}])
    emit(name + ' CONDITIONAL COMPARISONS', [{'generator': row['generator'], 'condition': row['condition'], 'panel': row['panel'], 'corpora': row['corpora_represented'], 'sample_occurrences': row['sample_occurrences'], 'distance_to_label_1_reference': row['reference_label_1']['ensemble_Wasserstein']['median'], 'generic_distance_to_label_1_reference': row['reference_label_1']['generic_centroid_distance']['median']} for row in summaries if row['panel'].startswith('question_mark_')])
    result = {'model': name, 'distinct_synthetic_inputs': len(new_rows), 'synthetic_direction_scores': int(synthetic_scores.size), 'frozen_probe_scores': len(new_rows) * 72, 'random_direction_scores': len(new_rows) * 96, 'real_reference_records_reused': 512, 'real_reference_scores_reverified': 512 * 168, 'corpus_panel_comparisons': len(records), 'unavailable_conditional_panels': len(skipped), 'condition_summary_rows': len(summaries), 'synthetic_scores_sha256': score_hash, 'synthetic_ensemble_sha256': ensemble_hash, 'verified_factual_labels_for_synthetic_news': False, 'new_classifier_fits': 0}
    save(f'models/{name}/summary.json', result)
    emit(name + ' SUMMARY', result)
    return result

def extractor__pool(h):
    assert h.ndim == 3
    assert h.shape[0] == 1
    assert h.shape[1] > 0
    h = h[0]
    return torch.stack([h[-1], h.mean(dim=0), h[-5:].mean(dim=0), h[-10:].mean(dim=0)]).float()

def extractor__extract(model, tokenizer, text, limit):
    inputs = tokenizer(text, return_tensors='pt', truncation=False, add_special_tokens=True)
    n = int(inputs['input_ids'].shape[1])
    assert 0 < n <= limit
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    output = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True)
    states = output.hidden_states
    expected = len(model.model.layers) + 1
    assert len(states) == expected
    values = torch.stack([pool(h) for h in states])
    result = values.cpu().numpy()
    assert result.shape == (expected, len(VIEWS), model.config.hidden_size)
    assert result.dtype == np.float32
    assert np.isfinite(result).all()
    return (result, n)

def functional_uncertainty__make_design(rows, namespace):
    y = np.asarray([int(row['label']) for row in rows], dtype=int)
    assert set(y) == {0, 1}
    groups = sorted({row['group'] for row in rows})
    gindex = {group: i for i, group in enumerate(groups)}
    membership = np.asarray([gindex[row['group']] for row in rows])
    strata = defaultdict(list)
    group_records = []
    for i, group in enumerate(groups):
        indices = np.flatnonzero(membership == i)
        counts = Counter(y[indices].tolist())
        signature = (counts.get(0, 0), counts.get(1, 0))
        strata[signature].append(i)
        group_records.append({'group': group, 'records': len(indices), 'label_0': signature[0], 'label_1': signature[1]})
    seed = SEED + int(hashlib.sha256(namespace.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    weights = np.zeros((BOOTSTRAPS, len(groups)), dtype=np.float64)
    for indices in strata.values():
        n = len(indices)
        weights[:, indices] = rng.multinomial(n, np.full(n, 1.0 / n), size=BOOTSTRAPS)
    assert np.all(weights.sum(axis=1) == len(groups))
    row_weights = weights[:, membership]
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    assert np.all(row_weights[:, positive].sum(axis=1) == len(positive))
    assert np.all(row_weights[:, negative].sum(axis=1) == len(negative))
    return {'labels': y, 'groups': groups, 'group_records': group_records, 'membership': membership, 'weights': weights, 'row_weights': row_weights, 'positive': positive, 'negative': negative, 'seed': seed}

def functional_uncertainty__bootstrap_auc(scores, design):
    scores = np.asarray(scores, dtype=np.float64)
    y = design['labels']
    p = design['positive']
    n = design['negative']
    assert scores.shape == y.shape
    assert np.isfinite(scores).all()
    differences = scores[p, None] - scores[None, n]
    comparisons = (differences > 0).astype(np.float64) + 0.5 * (differences == 0)
    observed = float(comparisons.mean())
    assert abs(observed - roc_auc_score(y, scores)) < 1e-12
    draws = np.empty(BOOTSTRAPS)
    weights = design['row_weights']
    for start in range(0, BOOTSTRAPS, BATCH):
        stop = min(start + BATCH, BOOTSTRAPS)
        wp = weights[start:stop, p]
        wn = weights[start:stop, n]
        numerator = (wp @ comparisons * wn).sum(axis=1)
        denominator = wp.sum(axis=1) * wn.sum(axis=1)
        assert np.all(denominator > 0)
        draws[start:stop] = numerator / denominator
    assert np.isfinite(draws).all()
    return (observed, draws)

def functional_uncertainty__bootstrap_mean(values, design):
    values = np.asarray(values, dtype=np.float64)
    weights = design['row_weights']
    assert values.shape == design['labels'].shape
    assert np.isfinite(values).all()
    draws = weights @ values / weights.sum(axis=1)
    return (float(values.mean()), draws)

def functional_uncertainty__interval(point, draws):
    draws = np.asarray(draws)
    assert draws.shape == (BOOTSTRAPS,)
    assert np.isfinite(draws).all()
    return {'estimate': float(point), 'bootstrap_standard_error': float(draws.std(ddof=1)), 'descriptive_percentile_95_interval': [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))], 'bootstrap_repetitions': BOOTSTRAPS, 'confirmatory_inference': False}

def functional_uncertainty__difference(a, b):
    return (a[0] - b[0], a[1] - b[1])

def functional_uncertainty__median_result(results):
    return (float(np.median([item[0] for item in results])), np.median(np.stack([item[1] for item in results]), axis=0))

def heldout__bootstrap_weights(y, groups, seed):
    group_indices = defaultdict(list)
    for i, group in enumerate(groups):
        group_indices[group].append(i)
    strata = defaultdict(list)
    for group, indices in group_indices.items():
        signature = tuple(sorted(set(y[indices].tolist())))
        strata[signature].append(indices)
    rng = np.random.default_rng(seed)
    weights = np.zeros((BOOTSTRAPS, len(y)), dtype=np.int32)
    for local in strata.values():
        count = len(local)
        draws = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAPS)
        for j, indices in enumerate(local):
            weights[:, indices] = draws[:, j, None]
    return weights

def heldout__weighted_auc(scores, y, weights):
    scores = np.asarray(scores)
    order = np.argsort(scores, kind='stable')
    ordered_scores = scores[order]
    ordered_y = y[order]
    starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
    output = np.empty(len(weights), dtype=np.float64)
    for a in range(0, len(weights), 128):
        b = min(a + 128, len(weights))
        w = weights[a:b, order].astype(np.float64)
        positive = np.add.reduceat(w * ordered_y, starts, axis=1)
        negative = np.add.reduceat(w * (1 - ordered_y), starts, axis=1)
        earlier_negatives = np.cumsum(negative, axis=1) - negative
        numerator = (positive * (earlier_negatives + 0.5 * negative)).sum(axis=1)
        denominator = positive.sum(axis=1) * negative.sum(axis=1)
        assert np.all(denominator > 0)
        output[a:b] = numerator / denominator
    return output

def interaction_resampling__weight_batches(data, name, repeats=100000):
    y = np.asarray(data['y'])
    groups = defaultdict(list)
    for i, g in enumerate(data['groups']):
        groups[str(g)].append(i)
    strata = defaultdict(list)
    for group in sorted(groups):
        idx = groups[group]
        signature = tuple(sorted(set(y[idx].tolist())))
        strata[signature].append(idx)
    generators = {sig: np.random.default_rng(seed((name, sig))) for sig in strata}
    for start in range(0, repeats, BATCH):
        count = min(BATCH, repeats - start)
        w = np.zeros((count, len(y)), dtype=np.int32)
        for sig, units in strata.items():
            n = len(units)
            draws = generators[sig].multinomial(n, np.full(n, 1 / n), size=count)
            for j, idx in enumerate(units):
                w[:, idx] = draws[:, j, None]
        yield w

def interaction_resampling__summarise(estimate, raw):
    d = finite(raw)
    result = {'estimate': float(estimate), 'valid_replicates': len(d), 'valid_fraction': len(d) / len(raw), 'lower_95': np.nan, 'upper_95': np.nan, 'bootstrap_SE': np.nan, 'p_raw': np.nan, 'status': 'ESTIMABLE'}
    if len(d) < 0.95 * len(raw):
        result['status'] = 'INSUFFICIENT_VALID_REPLICATES'
        return result
    if len(d) < 2 or np.std(d) <= EPS:
        result['status'] = 'DEGENERATE_DISTRIBUTION'
        return result
    lo, hi = np.quantile(d, [0.025, 0.975])
    p = (1 + np.count_nonzero(np.abs(d - estimate) >= abs(estimate))) / (len(d) + 1)
    result.update({'lower_95': float(lo), 'upper_95': float(hi), 'bootstrap_SE': float(np.std(d, ddof=1)), 'p_raw': float(p)})
    return result

def interaction_resampling__interaction(family, model, a, b):
    left = contrast_cache[a, model]
    right = contrast_cache[b, model]
    overlap = (model, a, b) in independence_blockers or (model, b, a) in independence_blockers
    for key in sorted(set(left) & set(right)):
        target, baseline, metric = key
        if metric != 'AUROC':
            continue
        ea, da = left[key]
        eb, db = right[key]
        identity = {'model': model, 'population_A': a, 'population_B': b, 'system': target, 'comparator': baseline, 'metric': metric, 'advantage_A': ea, 'advantage_B': eb, 'detected_overlap': overlap}
        if overlap:
            draws = np.full(B, np.nan)
        else:
            draws = da - db
        row = add(family, identity, ea - eb, draws)
        if overlap:
            row['status'] = 'DEPENDENCE_REQUIRES_JOINT_RESAMPLING'

def native_intervention__user_message(text, mapping):
    assert mapping in (0, 1)
    if mapping == 0:
        options = 'A: The question contains a false premise or false presupposition.\nB: The question does not contain a false premise or false presupposition.'
    else:
        options = 'A: The question does not contain a false premise or false presupposition.\nB: The question contains a false premise or false presupposition.'
    return PROMPT_QUESTION_PREFIX + text.strip() + '\n\nClassify the question above.\n' + options + '\nReply with only A or B.'

def native_intervention__baseline_margin(logits, mapping):
    a, b = logits
    return float(a - b if mapping == 0 else b - a)

def native_intervention__prompt_input(tokenizer, row, mapping, thinking=None):
    question = row['text'].strip()
    assert question
    message = user_message(question, mapping)
    rendered = tokenizer.apply_chat_template([{'role': 'user', 'content': message}], tokenize=False, add_generation_prompt=True, **{'enable_thinking': thinking} if thinking is not None else {})
    needle = PROMPT_QUESTION_PREFIX + question
    assert rendered.count(needle) == 1
    start = rendered.index(needle) + len(PROMPT_QUESTION_PREFIX)
    end = start + len(question)
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True, return_tensors='pt', truncation=False)
    offsets = encoded.pop('offset_mapping')[0].tolist()
    positions = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and (b > start)]
    assert positions
    position = positions[-1]
    a, b = offsets[position]
    assert a >= start
    assert b >= end or not rendered[b:end].strip()
    if b > end:
        assert not rendered[end:b].strip()
    length = encoded['input_ids'].shape[1]
    assert 0 <= position < length - 1
    assert length <= MAX_PROMPT_TOKENS
    return (encoded, position, {'prompt_sha256': digest(rendered), 'prompt_tokens': int(length), 'question_final_token_position': int(position), 'question_character_end': int(end), 'final_question_token_id': int(encoded['input_ids'][0, position])})

def native_intervention__forward(model, block, encoded, ids, capture_positions=None, edit_position=None, delta=None, expected_hidden=None):
    captured = {}
    intervention = {}
    handle = None

    def hook(module, args, output):
        if isinstance(output, tuple):
            hidden = output[0]
        elif torch.is_tensor(output):
            hidden = output
        else:
            raise TypeError(str(type(output)))
        assert hidden.shape[0] == 1
        assert hidden.shape[2] == 4096
        assert not captured and (not intervention)
        if capture_positions is not None:
            for site, position in capture_positions.items():
                h = hidden[0, position].float().clone()
                assert torch.isfinite(h).all().item()
                captured[site] = h
            return output
        assert edit_position is not None
        assert delta is not None
        h = hidden[0, edit_position].float()
        assert torch.equal(h, expected_hidden)
        replacement = (h - delta).to(hidden.dtype)
        actual = h - replacement.float()
        assert torch.isfinite(replacement).all().item()
        intervention.update({'hook_calls': 1, 'original_hidden_norm': float(h.norm().item()), 'proposed_delta_norm': float(delta.norm().item()), 'actual_delta_norm': float(actual.norm().item())})
        edited = hidden.clone()
        edited[0, edit_position] = replacement
        if isinstance(output, tuple):
            return (edited, *output[1:])
        return edited
    if capture_positions is not None or delta is not None:
        handle = block.register_forward_hook(hook)
    COUNTERS['forward_attempts'] += 1
    try:
        with torch.inference_mode():
            output = model(**encoded, use_cache=False, return_dict=True)
            all_logits = output.logits[0, -1].float()
            chosen_logits = all_logits[ids]
            answer_mass = torch.exp(torch.logsumexp(chosen_logits, dim=0) - torch.logsumexp(all_logits, dim=0))
            record = {'answer_logits': chosen_logits.cpu().numpy().tolist(), 'answer_token_probability_mass': float(answer_mass.item()), 'hook': intervention}
        assert len(record['answer_logits']) == 2
        assert np.isfinite(record['answer_logits']).all()
        assert 0 <= record['answer_token_probability_mass'] <= 1.000001
        if capture_positions is not None:
            assert set(captured) == set(capture_positions)
        if delta is not None:
            assert intervention['hook_calls'] == 1
        COUNTERS['forward_completed'] += 1
        return (record, captured)
    finally:
        if handle is not None:
            handle.remove()

def representation_removal__mean_contrast(x, indices, y):
    a = x[indices[y[indices] == 1]]
    b = x[indices[y[indices] == 0]]
    assert len(a) and len(b)
    return a.mean(axis=0) - b.mean(axis=0)

def representation_removal__geometry_record(a, b, basis):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return {'available': False, 'reason': 'Degenerate class-mean contrast'}
    pa = a @ basis
    pb = b @ basis
    fraction_a = float(np.dot(pa, pa) / na ** 2)
    fraction_b = float(np.dot(pb, pb) / nb ** 2)
    assert -1e-10 <= fraction_a <= 1 + 1e-10
    assert -1e-10 <= fraction_b <= 1 + 1e-10
    total = float(np.dot(a, b) / (na * nb))
    projected = float(np.dot(pa, pb) / (na * nb))
    return {'available': True, 'train_contrast_energy_fraction': max(0.0, min(1.0, fraction_a)), 'evaluation_contrast_energy_fraction': max(0.0, min(1.0, fraction_b)), 'full_contrast_cosine': total, 'projected_contribution_to_cosine': projected, 'remainder_contribution_to_cosine': total - projected}

def representation_removal__make_kernels(arrays, split, bases):
    train_global = split['train']
    test_global = split['test']
    indices = np.asarray(train_global + test_global, dtype=int)
    train = np.arange(len(train_global))
    test = np.arange(len(train), len(indices))
    y = labels[indices]
    n = len(indices)
    kernels = {key: np.zeros((n, n), dtype=np.float64) for key in SYSTEMS}
    geometry = []
    checks = []
    for li in range(3):
        for vi in range(4):
            x = arrays[indices, li, vi, :].astype(np.float64)
            norms = np.linalg.norm(x, axis=1, keepdims=True)
            assert np.all(norms > 1e-12)
            x /= norms
            gram = x @ x.T
            full = normalise_kernel(gram, train)
            centred = x - x[train].mean(axis=0)
            centred_gram = centred @ centred.T
            scale = float(np.diag(centred_gram)[train].mean())
            assert scale > 1e-14
            reconstructed = centred_gram / scale
            assert np.allclose(full, reconstructed, atol=1e-08, rtol=1e-08)
            kernels['full'] += full
            item = bases[li, vi]
            rank = item['rank']
            assert rank == 6
            local_bases = {'rhetorical': item['rhetorical'], 'pca': pca_basis(x, train, rank), **{f'random_{j:02d}': basis for j, basis in enumerate(item['random'])}}
            train_contrast = mean_contrast(x, train, y)
            test_contrast = mean_contrast(x, test, y)
            for key, basis in local_bases.items():
                assert basis.shape == (4096, rank)
                assert np.allclose(basis.T @ basis, np.eye(rank), atol=1e-06, rtol=1e-06)
                z = centred @ basis
                projected = z @ z.T / scale
                remainder = full - projected
                remainder = (remainder + remainder.T) / 2
                reconstruction_error = float(np.max(np.abs(full - projected - remainder)))
                assert reconstruction_error < 1e-10
                assert np.min(np.diag(remainder)) >= -1e-07
                remaining_trace = float(np.diag(remainder)[train].mean())
                assert 1e-12 < remaining_trace <= 1 + 1e-08
                kernels['remove_' + key] += remainder
                trace_matched = remainder / remaining_trace
                assert abs(np.diag(trace_matched)[train].mean() - 1) < 1e-08
                kernels['remove_trace_matched_' + key] += trace_matched
                checks.append({'layer_index': li, 'view': VIEWS[vi], 'subspace': key, 'rank': rank, 'remaining_training_trace': remaining_trace, 'removed_training_variance_fraction': 1.0 - remaining_trace, 'maximum_reconstruction_error': reconstruction_error})
                geometry.append({'layer_index': li, 'view': VIEWS[vi], 'subspace': key, **geometry_record(train_contrast, test_contrast, basis)})
    for key in kernels:
        kernels[key] /= 12
        assert np.isfinite(kernels[key]).all()
        assert np.allclose(kernels[key], kernels[key].T, atol=1e-10, rtol=1e-10)
    assert len(checks) == 120
    assert len(geometry) == 120
    return (kernels, train, test, y, checks, geometry)

def representation_removal__fit_scores(kernel, train, test, y, C):
    options = {'C': C, 'kernel': 'precomputed', 'class_weight': 'balanced', 'tol': 1e-05, 'max_iter': 100000, 'shrinking': True}
    xtrain = np.ascontiguousarray(kernel[np.ix_(train, train)])
    xtest = np.ascontiguousarray(kernel[np.ix_(test, train)])
    model = SVC(**options)
    model.fit(xtrain, y[train])
    COUNTERS['solver_attempts'] += 1
    initial_status = int(model.fit_status_)
    initial_iterations = model.n_iter_.tolist()
    retried = False
    if initial_status != 0:
        assert initial_status == 1
        retried = True
        options['max_iter'] = -1
        print('Solver retry:', 'C=', C, 'initial iterations=', initial_iterations, flush=True)
        model = SVC(**options)
        model.fit(xtrain, y[train])
        COUNTERS['solver_attempts'] += 1
        COUNTERS['solver_retries'] += 1
    assert model.fit_status_ == 0
    assert list(model.classes_) == [0, 1]
    scores = np.asarray(model.decision_function(xtest), dtype=np.float64)
    assert np.isfinite(scores).all()
    COUNTERS['new_classifier_results'] += 1
    return (scores, {'initial_fit_status': initial_status, 'initial_iterations': initial_iterations, 'retried': retried, 'final_fit_status': int(model.fit_status_), 'final_iterations': model.n_iter_.tolist()})

def resampling__group_weights(y, groups, seed, stratified=True):
    local_rng = np.random.default_rng(seed)
    index = defaultdict(list)
    for i, group in enumerate(groups):
        index[str(group)].append(i)
    strata = defaultdict(list)
    for indices in index.values():
        signature = tuple(sorted(set(y[indices].tolist()))) if stratified else ('all',)
        strata[signature].append(indices)
    weights = np.zeros((B, len(y)), dtype=np.int32)
    for local in strata.values():
        count = len(local)
        draws = local_rng.multinomial(count, np.full(count, 1.0 / count), size=B)
        for j, indices in enumerate(local):
            weights[:, indices] = draws[:, j, None]
    return weights

def resampling__weighted_metrics(scores, y, weights):
    scores = np.asarray(scores)
    y = np.asarray(y)
    order = np.argsort(-scores, kind='stable')
    s = scores[order]
    yy = y[order]
    starts = np.r_[0, np.flatnonzero(s[1:] != s[:-1]) + 1]
    output = {name: np.full(len(weights), np.nan) for name in METRICS}
    for a in range(0, len(weights), 128):
        b = min(a + 128, len(weights))
        w = weights[a:b, order].astype(float)
        pos = np.add.reduceat(w * yy, starts, axis=1)
        neg = np.add.reduceat(w * (1 - yy), starts, axis=1)
        tp = np.cumsum(pos, axis=1)
        fp = np.cumsum(neg, axis=1)
        P = tp[:, -1]
        N = fp[:, -1]
        valid = (P > 0) & (N > 0)
        with np.errstate(divide='ignore', invalid='ignore'):
            auc = (neg * (tp - 0.5 * pos)).sum(axis=1) / (P * N)
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0)
            ap = (precision * pos).sum(axis=1) / P
            tpr = tp / P[:, None]
            fpr = fp / N[:, None]
        x0 = np.column_stack([np.zeros(len(w)), fpr[:, :-1]])
        y0 = np.column_stack([np.zeros(len(w)), tpr[:, :-1]])
        dx = fpr - x0
        width = np.clip(0.1 - x0, 0, dx)
        ratio = np.divide(width, dx, out=np.zeros_like(width), where=dx > 0)
        end = y0 + ratio * (tpr - y0)
        area = (width * (y0 + end) / 2).sum(axis=1)
        partial = 0.5 * (1 + (area - 0.005) / 0.095)
        total = pos + neg
        cumulative = np.cumsum(total, axis=1)
        before = cumulative - total
        k = np.maximum(1, np.ceil(w.sum(axis=1) * 0.1))
        selected = np.clip(k[:, None] - before, 0, total)
        fractions = np.divide(pos, total, out=np.zeros_like(pos), where=total > 0)
        top_precision = (selected * fractions).sum(axis=1) / k
        for metric, value in zip(METRICS, (auc, ap, partial, top_precision)):
            value[~valid] = np.nan
            output[metric][a:b] = value
    return output

def resampling__observed(scores, y):
    values = weighted_metrics(scores, y, np.ones((1, len(y)), dtype=int))
    return {key: float(value[0]) for key, value in values.items()}

def resampling__domain_auc(scores, y, domains, weights):
    numerator = np.zeros(len(weights))
    denominator = np.zeros(len(weights))
    for domain in sorted(set(domains)):
        idx = np.flatnonzero(domains == domain)
        yy = y[idx]
        if len(set(yy.tolist())) < 2:
            continue
        w = weights[:, idx]
        p = w @ yy
        n = w @ (1 - yy)
        pairs = p * n
        values = weighted_metrics(scores[idx], yy, w)['AUROC']
        numerator += np.nan_to_num(values) * pairs
        denominator += pairs
    return np.divide(numerator, denominator, out=np.full(len(weights), np.nan), where=denominator > 0)

def synthetic_distances__standardise(scores, source_mean, source_sd):
    z = (np.asarray(scores) - np.asarray(source_mean)) / np.asarray(source_sd)
    assert z.ndim == 2 and z.shape[1] == 168 and np.isfinite(z).all()
    return z

def synthetic_distances__distances(synthetic_z, reference_z, indices, weights):
    synthetic = np.asarray(synthetic_z)[indices]
    reference = np.asarray(reference_z)
    assert synthetic.shape[1] == reference.shape[1] == 168
    per_direction = np.array([wasserstein_distance(synthetic[:, j], reference[:, j], v_weights=weights) for j in range(168)])
    return {'ensemble_Wasserstein': float(wasserstein_distance(synthetic[:, :72].mean(axis=1), reference[:, :72].mean(axis=1), v_weights=weights)), 'per_direction_Wasserstein': per_direction, 'ensemble_mean_difference': float(synthetic[:, :72].mean(axis=1).mean() - np.average(reference[:, :72].mean(axis=1), weights=weights))}

def transfer__sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()

def transfer__digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def transfer__load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def transfer__encoded(value):
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')

def transfer__atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_bytes(data)
    os.replace(temporary, path)

def transfer__fixed(path, data):
    if path.exists():
        assert path.read_bytes() == data, ('Immutable artifact mismatch', str(path))
    else:
        atomic(path, data)

def transfer__save(path, value):
    fixed(path, encoded(value))

def transfer__close(a, b, tolerance=1e-12):
    assert abs(float(a) - float(b)) <= tolerance, (a, b)

def transfer__sample_indices(rows, size, repeat, direction):
    if size == len(rows):
        return list(range(len(rows)))
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['group']].append(index)
    strata = defaultdict(list)
    for indices in groups.values():
        signature = tuple(sorted((int(rows[i]['label']) for i in indices)))
        strata[signature].append(indices)
    seed = int(digest(f'{SAMPLING_SEED}|{direction}|{size}|{repeat}')[:8], 16)
    rng = np.random.default_rng(seed)
    selected = []
    for signature, group_list in sorted(strata.items()):
        count = len(group_list) * size / len(rows)
        assert count == int(count)
        chosen = rng.choice(len(group_list), int(count), replace=False)
        for index in chosen:
            selected.extend(group_list[index])
    selected.sort()
    assert len(selected) == size
    assert Counter((int(rows[i]['label']) for i in selected)) == {0: size // 2, 1: size // 2}
    return selected

def transfer__one_view_kernels(arrays, n_train, name, li, vi, bases):
    x = normalise_rows(arrays[:, li, vi, :])
    kernels = {'generic': feature_kernel(x, n_train), 'rhetorical': feature_kernel(x @ bases[li, vi], n_train)}
    pca = PCA(n_components=RANK, svd_solver='randomized', random_state=SEED + li * 4 + vi)
    pca.fit(x[:n_train])
    kernels['PCA'] = feature_kernel(pca.transform(x), n_train)
    for j in range(8):
        seed = int(digest(f'{SEED}|{name}|{li}|{vi}|{j}')[:8], 16)
        rng = np.random.default_rng(seed)
        q, _ = np.linalg.qr(rng.normal(size=(4096, RANK)), mode='reduced')
        kernels[f'random_{j:02d}'] = feature_kernel(x @ q.astype(np.float32), n_train)
    return kernels

def transfer__fit_checkpoint(name, direction, identifier, training_rows, test_rows, kernel_builder):
    global new_fits, reused_fits
    directory = CHECKPOINTS / name / direction / identifier
    result_path = directory / 'results.json'
    receipt_path = directory / 'receipt.json'
    identity = {'execution_plan_sha256': PLAN_HASH, 'model': name, 'direction': direction, 'identifier': identifier, 'train_keys': [r['key'] for r in training_rows], 'test_keys': [r['key'] for r in test_rows]}
    y_train = np.asarray([int(r['label']) for r in training_rows])
    y_test = np.asarray([int(r['label']) for r in test_rows])
    if receipt_path.exists():
        receipt = load(receipt_path)
        assert receipt['sha256'] == sha(result_path)
        result = load(result_path)
        assert result['identity'] == identity
        assert result['labels'] == y_test.tolist()
        assert set(result['systems']) == set(SYSTEMS)
        for item in result['systems'].values():
            close(roc_auc_score(y_test, item['scores']), item['AUROC'])
        reused_fits += len(SYSTEMS)
        return result
    kernels = kernel_builder()
    assert set(kernels) == set(SYSTEMS)
    result = {'identity': identity, 'labels': y_test.tolist(), 'systems': {}}
    n = len(training_rows)
    for system in SYSTEMS:
        kernel = kernels[system]
        classifier = SVC(kernel='precomputed', C=1.0, class_weight='balanced', tol=1e-05, max_iter=-1)
        classifier.fit(kernel[:n, :n], y_train)
        assert classifier.fit_status_ == 0
        scores = classifier.decision_function(kernel[n:, :n])
        assert np.isfinite(scores).all()
        result['systems'][system] = {'AUROC': float(roc_auc_score(y_test, scores)), 'average_precision': float(average_precision_score(y_test, scores)), 'scores': scores.tolist()}
        new_fits += 1
    save(result_path, result)
    save(receipt_path, {'sha256': sha(result_path), 'execution_plan_sha256': PLAN_HASH, 'classifier_fits': len(SYSTEMS)})
    return result

def transfer__auc_values(result):
    values = {system: item['AUROC'] for system, item in result['systems'].items()}
    values['random_median'] = float(np.median([values[f'random_{j:02d}'] for j in range(8)]))
    return values

def development__summary():
    global a, ap, auc_draws, b, bootstrap_weights, comparisons, difference, draws, experiment, fold, grouped, item, name, point, random_keys, results, row, seed, summaries, system, weights, y
    grouped = defaultdict(list)
    for row in all_results:
        grouped[row['model'], row['experiment']].append(row)

    def bootstrap_weights(y, groups, seed):
        group_indices = defaultdict(list)
        for i, group in enumerate(groups):
            group_indices[group].append(i)
        strata = defaultdict(list)
        for group, indices in group_indices.items():
            labels = tuple(sorted(set(y[indices].tolist())))
            strata[labels].append(indices)
        rng = np.random.default_rng(seed)
        weights = np.zeros((BOOTSTRAPS, len(y)), dtype=np.int32)
        for local in strata.values():
            count = len(local)
            draws = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAPS)
            for j, indices in enumerate(local):
                weights[:, indices] = draws[:, j, None]
        return weights

    def auc_draws(scores, y, weights):
        p = np.flatnonzero(y == 1)
        n = np.flatnonzero(y == 0)
        comparison = scores[p, None] - scores[None, n]
        wins = (comparison > 0).astype(float) + 0.5 * (comparison == 0)
        output = np.empty(BOOTSTRAPS)
        for start in range(0, BOOTSTRAPS, 64):
            stop = min(start + 64, BOOTSTRAPS)
            wp = weights[start:stop, p]
            wn = weights[start:stop, n]
            denominator = wp.sum(axis=1) * wn.sum(axis=1)
            assert np.all(denominator > 0)
            output[start:stop] = (wp @ wins * wn).sum(axis=1) / denominator
        return output
    summaries = []
    for (name, experiment), results in sorted(grouped.items()):
        point = defaultdict(list)
        draws = defaultdict(list)
        ap = defaultdict(list)
        for fold in results:
            y = np.asarray(fold['labels'])
            seed = int(digest(f"{SEED}|bootstrap|{experiment}|{fold['split_id']}")[:8], 16)
            weights = bootstrap_weights(y, fold['test_groups'], seed)
            for system, item in fold['systems'].items():
                point[system].append(item['AUROC'])
                ap[system].append(item['average_precision'])
                draws[system].append(auc_draws(np.asarray(item['scores']), y, weights))
        point = {key: float(np.mean(values)) for key, values in point.items()}
        draws = {key: np.mean(values, axis=0) for key, values in draws.items()}
        random_keys = [f'random_{j:02d}' for j in range(8)]
        point['random_median'] = float(np.median([point[key] for key in random_keys]))
        draws['random_median'] = np.median(np.stack([draws[key] for key in random_keys]), axis=0)
        comparisons = []
        for a, b in [('rhetorical', 'generic'), ('rhetorical', 'PCA'), ('rhetorical', 'random_median'), ('rhetorical', 'TFIDF'), ('generic_plus_rhetorical', 'generic'), ('generic_plus_rhetorical', 'generic_plus_PCA'), ('lexical_generic_plus_rhetorical', 'lexical_generic')]:
            difference = draws[a] - draws[b]
            comparisons.append({'system': a, 'comparator': b, 'mean_fold_AUROC_difference': point[a] - point[b], 'conditional_descriptive_95_interval': [float(np.quantile(difference, 0.025)), float(np.quantile(difference, 0.975))], 'training_uncertainty_included': False})
        summaries.append({'model': name, 'experiment': experiment, 'evaluation_folds': len(results), 'mean_fold_AUROC': point, 'mean_fold_average_precision': {key: float(np.mean(values)) for key, values in ap.items()}, 'comparisons': comparisons, 'development_only': True})
    save('development_statistical_summary.json', summaries)
    emit('MISINFORMATION DEVELOPMENT RESULTS', summaries)

def heldout__summary():
    global bootstrap_weights, comparator, comparisons, difference, draws, estimate, estimates, experiment, is_primary, item, joint_success, lower, name, primary_results, random_keys, result, row, s_check, scores, seed, summaries, system, unweighted, w_check, weighted_auc, weights, y, y_check

    def bootstrap_weights(y, groups, seed):
        group_indices = defaultdict(list)
        for i, group in enumerate(groups):
            group_indices[group].append(i)
        strata = defaultdict(list)
        for group, indices in group_indices.items():
            signature = tuple(sorted(set(y[indices].tolist())))
            strata[signature].append(indices)
        rng = np.random.default_rng(seed)
        weights = np.zeros((BOOTSTRAPS, len(y)), dtype=np.int32)
        for local in strata.values():
            count = len(local)
            draws = rng.multinomial(count, np.full(count, 1 / count), size=BOOTSTRAPS)
            for j, indices in enumerate(local):
                weights[:, indices] = draws[:, j, None]
        return weights

    def weighted_auc(scores, y, weights):
        scores = np.asarray(scores)
        order = np.argsort(scores, kind='stable')
        ordered_scores = scores[order]
        ordered_y = y[order]
        starts = np.r_[0, np.flatnonzero(ordered_scores[1:] != ordered_scores[:-1]) + 1]
        output = np.empty(len(weights), dtype=np.float64)
        for a in range(0, len(weights), 128):
            b = min(a + 128, len(weights))
            w = weights[a:b, order].astype(np.float64)
            positive = np.add.reduceat(w * ordered_y, starts, axis=1)
            negative = np.add.reduceat(w * (1 - ordered_y), starts, axis=1)
            earlier_negatives = np.cumsum(negative, axis=1) - negative
            numerator = (positive * (earlier_negatives + 0.5 * negative)).sum(axis=1)
            denominator = positive.sum(axis=1) * negative.sum(axis=1)
            assert np.all(denominator > 0)
            output[a:b] = numerator / denominator
        return output
    y_check = np.array([0, 1, 0, 1, 0, 1])
    s_check = np.array([0.1, 0.3, 0.3, 0.8, 0.5, 0.5])
    w_check = np.array([[1, 2, 3, 1, 2, 4]])
    assert np.allclose(weighted_auc(s_check, y_check, w_check), roc_auc_score(y_check, s_check, sample_weight=w_check[0]), atol=1e-12)
    summaries = []
    primary_results = []
    for result in results:
        name = result['model']
        experiment = result['experiment']
        y = np.asarray(result['labels'])
        seed = int(digest(f'FN-D01|20261226|{experiment}')[:8], 16)
        weights = bootstrap_weights(y, result['test_groups'], seed)
        estimates = {}
        draws = {}
        for system, item in result['systems'].items():
            scores = np.asarray(item['scores'])
            unweighted = weighted_auc(scores, y, np.ones((1, len(y)), dtype=np.int32))[0]
            assert abs(unweighted - item['AUROC']) < 1e-12
            estimates[system] = item['AUROC']
            draws[system] = weighted_auc(scores, y, weights)
        random_keys = [f'random_{i:02d}' for i in range(8)]
        estimates['random_median'] = float(np.median([estimates[key] for key in random_keys]))
        draws['random_median'] = np.median(np.stack([draws[key] for key in random_keys]), axis=0)
        comparisons = []
        for system, comparator in [('rhetorical', 'generic'), ('rhetorical', 'PCA'), ('rhetorical', 'random_median'), ('rhetorical', 'TFIDF'), ('generic_plus_rhetorical', 'generic'), ('generic_plus_rhetorical', 'generic_plus_PCA'), ('lexical_generic_plus_rhetorical', 'lexical_generic')]:
            difference = draws[system] - draws[comparator]
            estimate = estimates[system] - estimates[comparator]
            is_primary = experiment == 'CREPE_to_FalseQA_confirmation' and system == 'rhetorical' and (comparator in {'generic', 'PCA'})
            row = {'model': name, 'experiment': experiment, 'system': system, 'comparator': comparator, 'AUROC_difference': estimate, 'descriptive_95_interval': [float(np.quantile(difference, 0.025)), float(np.quantile(difference, 0.975))], 'bootstrap_SE': float(np.std(difference, ddof=1)), 'primary_comparison': is_primary, 'training_uncertainty_included': False}
            if is_primary:
                lower = float(np.quantile(difference, ALPHA))
                row['one_sided_alpha'] = ALPHA
                row['adjusted_one_sided_lower_bound'] = lower
                row['primary_success'] = lower > 0
                primary_results.append(row)
            comparisons.append(row)
        summaries.append({'model': name, 'experiment': experiment, 'records': len(y), 'label_counts': {str(k): int(v) for k, v in Counter(y.tolist()).items()}, 'resampling_groups': len(set(result['test_groups'])), 'AUROC': estimates, 'average_precision': {system: item['average_precision'] for system, item in result['systems'].items()}, 'comparisons': comparisons})
    assert len(primary_results) == 4
    joint_success = all((row['primary_success'] for row in primary_results))
    save('primary_confirmation_results.json', {'protocol_sha256': PLAN_HASH, 'comparisons': primary_results, 'primary_joint_success': joint_success, 'thresholds_changed_after_scoring': False, 'negative_or_inconclusive_results_retained': True})
    save('heldout_evaluation_summaries.json', summaries)
    emit('PRIMARY CONFIRMATION RESULTS', {'comparisons': primary_results, 'primary_joint_success': joint_success})
    emit('ALL HELDOUT EVALUATION RESULTS', summaries)
METHODS = {'development': {'sha': development__sha, 'digest': development__digest, 'norm': development__norm, 'load': development__load, 'data_bytes': development__data_bytes, 'atomic': development__atomic, 'fixed': development__fixed, 'save': development__save, 'emit': development__emit, 'token_count': development__token_count, 'normalise_rows': development__normalise_rows, 'normalise_kernel': development__normalise_kernel, 'feature_kernel': development__feature_kernel, 'surface': development__surface, 'lexical_kernels': development__lexical_kernels, 'fixed_bases': development__fixed_bases, 'representation_kernels': development__representation_kernels, 'fit_split': development__fit_split, 'bootstrap_weights': development__bootstrap_weights, 'auc_draws': development__auc_draws}, 'distribution_reference': {'norm': distribution_reference__norm, 'qmark': distribution_reference__qmark, 'eligible_text': distribution_reference__eligible_text, 'selection_key': distribution_reference__selection_key, 'fixed_directions': distribution_reference__fixed_directions, 'reference_weights': distribution_reference__reference_weights, 'normalised_view_centroids': distribution_reference__normalised_view_centroids, 'centroid_distance': distribution_reference__centroid_distance, 'distance_summary': distribution_reference__distance_summary, 'analyse_model': distribution_reference__analyse_model}, 'extractor': {'pool': extractor__pool, 'extract': extractor__extract}, 'functional_uncertainty': {'make_design': functional_uncertainty__make_design, 'bootstrap_auc': functional_uncertainty__bootstrap_auc, 'bootstrap_mean': functional_uncertainty__bootstrap_mean, 'interval': functional_uncertainty__interval, 'difference': functional_uncertainty__difference, 'median_result': functional_uncertainty__median_result}, 'heldout': {'bootstrap_weights': heldout__bootstrap_weights, 'weighted_auc': heldout__weighted_auc}, 'interaction_resampling': {'weight_batches': interaction_resampling__weight_batches, 'summarise': interaction_resampling__summarise, 'interaction': interaction_resampling__interaction}, 'native_intervention': {'user_message': native_intervention__user_message, 'baseline_margin': native_intervention__baseline_margin, 'prompt_input': native_intervention__prompt_input, 'forward': native_intervention__forward}, 'representation_removal': {'mean_contrast': representation_removal__mean_contrast, 'geometry_record': representation_removal__geometry_record, 'make_kernels': representation_removal__make_kernels, 'fit_scores': representation_removal__fit_scores}, 'resampling': {'group_weights': resampling__group_weights, 'weighted_metrics': resampling__weighted_metrics, 'observed': resampling__observed, 'domain_auc': resampling__domain_auc}, 'synthetic_distances': {'standardise': synthetic_distances__standardise, 'distances': synthetic_distances__distances}, 'transfer': {'sha': transfer__sha, 'digest': transfer__digest, 'load': transfer__load, 'encoded': transfer__encoded, 'atomic': transfer__atomic, 'fixed': transfer__fixed, 'save': transfer__save, 'close': transfer__close, 'sample_indices': transfer__sample_indices, 'one_view_kernels': transfer__one_view_kernels, 'fit_checkpoint': transfer__fit_checkpoint, 'auc_values': transfer__auc_values}}

def plot_effects(destination):
    from pathlib import Path
    import numpy as np, pandas as pd, matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT = Path(__file__).resolve().parent
    p = ROOT / 'results/statistical'
    q = ROOT / 'results/experimental'
    out = destination
    out.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelsize': 10, 'axes.titlesize': 11, 'figure.dpi': 150, 'savefig.dpi': 300})
    colors = {'Qwen': '#176A9A', 'Llama': '#A65A20'}

    def save(fig, name):
        fig.savefig(out / (name + '.png'), bbox_inches='tight', pad_inches=0.13)
        fig.savefig(out / (name + '.pdf'), bbox_inches='tight', pad_inches=0.13)
        plt.close(fig)
    d = pd.read_csv(q / '4_primary_contrasts.csv')
    fig, ax = plt.subplots(figsize=(7.4, 2.85))
    yy = np.arange(len(d))[::-1]
    for i, r in d.iterrows():
        x = r.Difference_pp
        y = yy[i]
        c = colors[r.Model]
        ax.errorbar(x, y, xerr=[[x - r.Descriptive_95_lower_pp], [r.Descriptive_95_upper_pp - x]], fmt='o', c=c, capsize=3, lw=1.6)
        ax.scatter(r.Adjusted_lower_pp, y, marker='|', s=130, c='black', zorder=4)
        ax.annotate(f'{x:+.2f}', (r.Descriptive_95_upper_pp, y), xytext=(6, 0), textcoords='offset points', va='center', fontsize=9)
    ax.axvline(0, c='0.45', ls='--', lw=1)
    ax.set_yticks(yy, [f"{r.Model}: R − {('G' if r.Comparator == 'generic' else 'P')}" for _, r in d.iterrows()])
    ax.set_xlabel('AUROC difference (percentage points)')
    ax.set_xlim(-1, 6.5)
    ax.set_ylim(-0.6, 3.6)
    ax.grid(axis='x', alpha=0.15)
    fig.tight_layout()
    save(fig, 'figure_02')
    d = pd.read_csv(p / 'cross_task_interactions.csv')
    d = d[d.system == 'rhetorical'].copy()
    fig, axs = plt.subplots(1, 2, figsize=(7.6, 4.1), gridspec_kw={'width_ratios': [1.3, 1]})
    for ax, df, title in [(axs[0], d, 'a  Benchmark interactions'), (axs[1], pd.read_csv(p / 'directional_interactions.csv'), 'b  Transfer direction')]:
        df = df.sort_values(['model', 'population_B', 'comparator'])
        ys = np.arange(len(df))[::-1]
        labels = []
        for y, (_, r) in zip(ys, df.iterrows()):
            c = colors[r.model]
            x = r.estimate * 100
            lo = r.lower_95 * 100
            hi = r.upper_95 * 100
            ax.errorbar(x, y, xerr=[[x - lo], [hi - x]], fmt='o', mfc=c if r.p_holm < 0.05 else 'white', mec=c, c=c, capsize=2.5, lw=1.3)
            k = 'G' if r.comparator == 'generic' else 'P'
            labels.append(f'{r.model} {r.population_B} vs {k}' if ax == axs[0] else f'{r.model} vs {k}')
        ax.axvline(0, c='0.45', ls='--', lw=1)
        ax.set_yticks(ys, labels, fontsize=8)
        ax.set_ylim(-0.6, len(df) - 0.4)
        ax.set_title(title, loc='left', fontweight='bold')
        ax.set_xlabel('Interaction (pp)')
        ax.grid(axis='x', alpha=0.13)
    fig.tight_layout(w_pad=2)
    save(fig, 'figure_08')
    d = pd.read_csv(p / 'metric_contrasts.csv')
    d = d[(d.population == 'FalseQA') & (d.system == 'generic_plus_rhetorical') & d.metric.isin(['AUROC', 'average_precision'])]
    pair = pd.read_csv(p / 'pair_complementarity.csv')
    pair = pair[pair.system == 'generic_plus_rhetorical']
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.7), gridspec_kw={'width_ratios': [1.2, 1]})
    a = axs[0]
    for i, (_, r) in enumerate(d.sort_values(['model', 'comparator', 'metric']).iterrows()):
        y = 7 - i
        x = r.estimate * 100
        c = colors[r.model]
        a.errorbar(x, y, xerr=[[x - r.lower_95 * 100], [r.upper_95 * 100 - x]], fmt='o', c=c, capsize=2, lw=1.4)
    a.set_yticks(np.arange(8)[::-1], [f"{r.model} / {('G' if r.comparator == 'generic' else 'G+P')} / {('AUC' if r.metric == 'AUROC' else 'AP')}" for _, r in d.sort_values(['model', 'comparator', 'metric']).iterrows()], fontsize=8)
    a.axvline(0, c='.45', ls='--')
    a.set_xlabel('G+R advantage (pp)')
    a.set_title('a  Aggregate ranking', loc='left', fontweight='bold')
    a.set_xlim(0, 4.3)
    a = axs[1]
    y = np.arange(4)[::-1]
    for j, (_, r) in enumerate(pair.iterrows()):
        a.barh(y[j], r.target_only_strict_win, color='#287B9B', height=0.55)
        a.barh(y[j], -r.comparator_only_strict_win, color='#BE7850', height=0.55)
        a.text(r.target_only_strict_win + 1, y[j], str(r.target_only_strict_win), ha='left', va='center', fontsize=9)
        a.text(-r.comparator_only_strict_win - 1, y[j], str(r.comparator_only_strict_win), ha='right', va='center', fontsize=9)
    a.set_yticks(y, [f"{r.model} / {('G' if r.comparator == 'generic' else 'G+P')}" for _, r in pair.iterrows()], fontsize=8)
    a.axvline(0, c='.45', lw=1)
    a.set_xlim(-32, 63)
    a.set_xticks([-20, 0, 20, 40, 60], ['20', '0', '20', '40', '60'])
    a.set_xlabel('Regressions  |  Corrections')
    a.set_title('b  Candidate-pair changes', loc='left', fontweight='bold')
    fig.tight_layout(w_pad=2)
    save(fig, 'figure_06')
    r = pd.read_csv(q / '6_representation_removal.csv')
    n = pd.read_csv(q / '7_native_interventions.csv')
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.3))
    for i, (_, row) in enumerate(r.iterrows()):
        for j, (val, lo, hi) in enumerate([('Excess_vs_random_pp', 'Random_lower_pp', 'Random_upper_pp'), ('Excess_vs_PCA_pp', 'PCA_lower_pp', 'PCA_upper_pp')]):
            x = row[val]
            y = 3 - (2 * i + j)
            axs[0].errorbar(x, y, xerr=[[x - row[lo]], [row[hi] - x]], fmt='o', c=colors[row.Model], capsize=3)
    axs[0].set_yticks([3, 2, 1, 0], ['Qwen vs random', 'Qwen vs PCA', 'Llama vs random', 'Llama vs PCA'], fontsize=8)
    axs[0].set_xlabel('Excess AUROC loss (pp)')
    axs[0].set_title('a  Downstream removal', loc='left', fontweight='bold')
    for i, (_, row) in enumerate(n.iterrows()):
        x = row.Excess_margin_loss_vs_random
        axs[1].errorbar(x, 3 - i, xerr=[[x - row.Lower], [row.Upper - x]], fmt='o', c=colors[row.Model], capsize=3)
    axs[1].set_yticks([3, 2, 1, 0], [f'{r.Model} {r.Target}' for _, r in n.iterrows()], fontsize=8)
    axs[1].set_xlabel('Excess answer-margin loss')
    axs[1].set_title('b  Native intervention', loc='left', fontweight='bold')
    for ax in axs:
        ax.axvline(0, c='.45', ls='--')
        ax.set_ylim(-0.6, 3.6)
        ax.grid(axis='x', alpha=0.15)
    fig.tight_layout(w_pad=2)
    save(fig, 'figure_13')
    d = pd.read_csv(q / 'S6_domain_decomposition.csv')
    d = d[d.system == 'generic']
    s = pd.read_csv(q / 'S8_screening_metrics.csv')
    s = s[(s.dataset == 'BuzzfeedUSE') & s.system.isin(['generic', 'rhetorical', 'PCA', 'generic_plus_rhetorical', 'TFIDF'])]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.4))
    a = axs[0]
    for i, (_, r) in enumerate(d.iterrows()):
        y = 3 - i
        a.plot([r.pooled_AUROC_known_domains, r.within_domain_AUROC], [y, y], c='0.5', lw=1.5)
        a.scatter(r.pooled_AUROC_known_domains, y, c='#176A9A', marker='o', label='Pooled' if i == 0 else None)
        a.scatter(r.within_domain_AUROC, y, c='#A65A20', marker='D', label='Within domain' if i == 0 else None)
    a.set_yticks([3, 2, 1, 0], [f'{r.dataset}\n{r.model}' for _, r in d.iterrows()], fontsize=8)
    a.set_xlim(0.7, 0.98)
    a.set_xlabel('AUROC')
    a.set_title('a  Generic representation', loc='left', fontweight='bold')
    a.legend(loc='lower center', bbox_to_anchor=(0.5, -0.37), ncol=2, fontsize=8, frameon=False)
    a = axs[1]
    names = ['generic', 'PCA', 'rhetorical', 'generic_plus_rhetorical', 'TFIDF']
    lab = ['G', 'P', 'R', 'G+R', 'TF-IDF']
    y = np.arange(5)[::-1]
    for model, offset in [('Qwen', 0.13), ('Llama', -0.13)]:
        for j, name in enumerate(names):
            r = s[(s.model == model) & (s.system == name)].iloc[0]
            a.barh(y[j] + offset, r.average_precision, height=0.24, color=colors[model], label=model if j == 0 else None)
    a.axvline(14 / 340, c='.5', ls='--', lw=1, label='Prevalence')
    a.set_yticks(y, lab)
    a.set_xlim(0, 0.65)
    a.set_xlabel('Average precision')
    a.set_title('b  Rare-positive article screening', loc='left', fontweight='bold')
    a.legend(loc='lower center', bbox_to_anchor=(0.5, -0.37), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout(w_pad=2)
    save(fig, 'additional_veracity')
    s = pd.read_csv(q / 'B1_synthetic_distributions.csv')
    s = s[s.Condition.isin(['Unrestricted', 'Full constraints'])]
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 3.1), sharey=True)
    for ax, model in zip(axs, ['Qwen', 'Llama']):
        for i, gen in enumerate(['Qwen2.5', 'Phi', 'DeepSeek']):
            d = s[s.Generator == gen]
            y = 2 - i
            for offset, panel, col, m in [(0.12, 'occurrence', '#176A9A', 'o'), (-0.12, 'unique_normalised', '#A65A20', 'D')]:
                x = d[model + '_' + panel].to_numpy()
                ax.plot(x, [y + offset, y + offset], c=col, lw=1.4)
                ax.scatter(x[0], y + offset, s=45, marker=m, facecolors='white', edgecolors=col)
                ax.scatter(x[1], y + offset, s=38, marker=m, color=col)
        ax.set_title(model + ' evaluator', loc='left', fontweight='bold')
        ax.set_xlabel('Wasserstein distance')
        ax.set_yticks([2, 1, 0], ['Qwen2.5', 'Phi', 'DeepSeek'])
        ax.set_ylim(-0.5, 2.5)
        ax.grid(axis='x', alpha=0.15)
    fig.tight_layout()
    save(fig, 'additional_synthetic')

def plot_diagnostics(destination):
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    ROOT = Path(__file__).resolve().parent
    E = ROOT / 'results/experimental'
    S = ROOT / 'results/statistical'
    OUT = destination
    OUT.mkdir(exist_ok=True)
    models = ('Qwen', 'Llama')
    pops = ('FalseQA', 'AVeriTeC', 'BuzzfeedUSE')
    dirs = ('CREPE_to_FalseQA', 'FalseQA_to_CREPE')
    systems = ('TFIDF', 'generic', 'rhetorical', 'PCA', 'generic_plus_rhetorical')
    names = {'TFIDF': 'TF-IDF', 'generic': 'Generic', 'rhetorical': 'Rhetorical', 'PCA': 'PCA', 'generic_plus_rhetorical': 'Generic + R', 'random_median': 'Random median'}
    col = dict(zip(systems, ('#999999', '#466A85', '#B66C51', '#78917A', '#6F5A99')))
    col['random_median'] = '#555555'

    def read(path):
        return pd.read_csv(path, float_precision='round_trip')

    def save(fig, n):
        for ext in ('png', 'pdf'):
            fig.savefig(OUT / f'figure_{n:02d}.{ext}', dpi=300, bbox_inches='tight')
        plt.close(fig)
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
    curve = read(E / 'heldout_curve_coordinates.csv')
    metrics = read(ROOT / 'results/reconstruction/independent_prediction_metrics.csv')
    for kind, n in [('ROC', 3), ('PR', 4)]:
        fig, axs = plt.subplots(3, 2, figsize=(8.5, 10), constrained_layout=True)
        for i, pop in enumerate(pops):
            for j, m in enumerate(models):
                a = axs[i, j]
                for sys in systems:
                    rows = curve[(curve.dataset == pop) & (curve.model == m) & (curve.system == sys) & (curve.curve == kind)]
                    assert len(rows)
                    met = 'AUROC' if kind == 'ROC' else 'average_precision'
                    v = metrics[(metrics.population == pop) & (metrics.model == m) & (metrics.system == sys) & (metrics.metric == met)].independent_value.iloc[0]
                    a.plot(rows.x, rows.y, color=col[sys], label=f'{names[sys]} ({v:.3f})')
                if kind == 'ROC':
                    a.plot([0, 1], [0, 1], '--', color='.6')
                    a.set(xlabel='False-positive rate', ylabel='True-positive rate')
                else:
                    a.axhline({'FalseQA': 683 / 1366, 'AVeriTeC': 238 / 303, 'BuzzfeedUSE': 14 / 340}[pop], ls='--', color='.6')
                    a.set(xlabel='Recall', ylabel='Precision')
                a.set(title=f'{pop} | {m}', xlim=(0, 1), ylim=(0, 1))
                a.legend(frameon=False, fontsize=7)
        save(fig, n)
    d = metrics[(metrics.metric == 'AUROC') & metrics.population.isin(pops)]
    fig, axs = plt.subplots(3, 2, figsize=(8, 7), constrained_layout=True)
    for i, pop in enumerate(pops):
        for j, m in enumerate(models):
            a = axs[i, j]
            rows = d[(d.population == pop) & (d.model == m)].set_index('system').independent_value
            vals = [rows[f'random_{k:02d}'] for k in range(8)]
            a.scatter(range(1, 9), vals, color='.4')
            a.axhline(rows.generic, color=col['generic'], label='Generic')
            a.axhline(rows.rhetorical, color=col['rhetorical'], label='Rhetorical')
            a.axhline(rows.PCA, color=col['PCA'], label='PCA')
            a.set(title=f'{pop} | {m}', xlabel='Random projection', ylabel='AUROC')
            a.legend(fontsize=7, frameon=False)
    save(fig, 5)
    d = read(E / 'S5_lexical_overlap.csv')
    fig, axs = plt.subplots(1, 2, figsize=(8, 3.8), constrained_layout=True)
    for a, m in zip(axs, models):
        for sys in ('generic', 'rhetorical', 'generic_plus_rhetorical'):
            q = d[(d.model == m) & (d.system == sys)]
            a.plot(q.lexical_overlap_bin, q.pair_concordance, marker='o', label=names[sys], color=col[sys])
        a.set(title=m, ylabel='Candidate-pair concordance', xlabel='Word-set Jaccard overlap', ylim=(0, 1))
        a.legend(frameon=False)
    save(fig, 7)
    d = read(E / 'S1_layer_pooling.csv')
    for comparator, n in [('generic', 9), ('PCA', 10)]:
        fig, axs = plt.subplots(2, 2, figsize=(8, 5.7), constrained_layout=True)
        mx = max(abs(100 * (d.rhetorical - d[comparator])))
        for i, direction in enumerate(dirs):
            for j, m in enumerate(models):
                q = d[(d.direction == direction) & (d.model == m)].sort_values('layer_position')
                mat = q.pivot(index='layer_index', columns='pooling', values='rhetorical') - q.pivot(index='layer_index', columns='pooling', values=comparator)
                mat = 100 * mat[['last', 'mean', 'last5', 'last10']]
                a = axs[i, j]
                im = a.imshow(mat, cmap='RdBu', vmin=-mx, vmax=mx, aspect='auto')
                for u in range(3):
                    for v in range(4):
                        a.text(v, u, f'{mat.iloc[u, v]:+.1f}', ha='center', va='center', color='white' if abs(mat.iloc[u, v]) > 0.65 * mx else 'black')
                a.set(xticks=range(4), xticklabels=mat.columns, yticks=range(3), yticklabels=mat.index, title=f'{direction} | {m}', ylabel='Hidden-state layer')
        fig.colorbar(im, ax=axs.ravel().tolist(), label='AUROC difference (pp)')
        save(fig, n)
    d = read(E / 'S2_learning_all_repeats.csv')
    fig, axs = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for i, di in enumerate(dirs):
        for j, m in enumerate(models):
            a = axs[i, j]
            rows = d[(d.direction == di) & (d.model == m)]
            for sys in ('generic', 'rhetorical', 'PCA', 'random_median'):
                q = rows.groupby('training_records')[sys].agg(['mean', 'min', 'max'])
                a.plot(q.index, q['mean'], marker='o', color=col[sys], label=names[sys])
                a.fill_between(q.index, q['min'], q['max'], color=col[sys], alpha=0.12)
            a.axhline(0.5, color='.6', ls='--')
            a.set_xscale('log', base=2)
            a.set(xticks=[32, 64, 128, 256], xticklabels=[32, 64, 128, 256], ylim=(0, 1), title=f'{di} | {m}', xlabel='Training records', ylabel='AUROC')
            a.legend(frameon=False)
    save(fig, 11)
    d = read(S / 'directional_consistency.csv')
    fig, a = plt.subplots(figsize=(8, 4), constrained_layout=True)
    for (m, c), q in d.groupby(['model', 'comparator']):
        q = q.sort_values('checkpoint')
        a.scatter(range(len(q)), 100 * q.interaction, label=f'{m} vs {c}', s=18)
    a.axhline(0, ls='--', color='.5')
    a.set(xlabel='Matched training configuration', ylabel='Directional interaction (pp)')
    a.legend(frameon=False)
    save(fig, 12)
    d = read(E / 'S6_domain_decomposition.csv')
    fig, axs = plt.subplots(2, 2, figsize=(8, 6), constrained_layout=True)
    for i, pop in enumerate(pops[1:]):
        for j, m in enumerate(models):
            a = axs[i, j]
            q = d[(d.dataset == pop) & (d.model == m)].set_index('system').loc[['generic', 'rhetorical', 'PCA']]
            x = np.arange(3)
            for k, (key, name) in enumerate([('pooled_AUROC_known_domains', 'Pooled'), ('within_domain_AUROC', 'Within'), ('between_domain_AUROC', 'Between')]):
                a.bar(x + (k - 1) * 0.24, q[key], width=0.23, label=name)
            a.set(xticks=x, xticklabels=['Generic', 'Rhetorical', 'PCA'], ylim=(0, 1), title=f'{pop} | {m}', ylabel='AUROC')
            a.legend(frameon=False)
    save(fig, 14)
    d = read(E / 'B1_synthetic_distributions.csv')
    fig, axs = plt.subplots(2, 1, figsize=(9, 6.3), constrained_layout=True)
    x = np.arange(len(d))
    for a, m in zip(axs, models):
        a.bar(x - 0.19, d[m + '_occurrence'], 0.36, label='Occurrence-weighted')
        a.bar(x + 0.19, d[m + '_unique_normalised'], 0.36, label='Unique normalised text')
        a.set(xticks=x, xticklabels=d.Generator + '\n' + d.Condition, title=m + ' evaluator', ylabel='Wasserstein distance')
        a.tick_params(axis='x', labelrotation=28)
        a.legend(frameon=False)
    save(fig, 15)

def plot_framework(destination):
    from pathlib import Path
    output = destination
    output.mkdir(exist_ok=True)
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    import matplotlib as mpl
    mpl.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9.6, 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, ax = plt.subplots(figsize=(8.0, 4.07))
    ax.set(xlim=(0, 10), ylim=(-0.15, 5.35))
    ax.axis('off')
    grey = '#E9EEF2'
    blue = '#DDEBF7'
    green = '#E1F0E9'
    yellow = '#F5EADF'
    edge = '#526979'

    def box(x, y, w, h, t, fc=grey, fs=9.6, weight='normal'):
        p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.05,rounding_size=0.07', fc=fc, ec=edge, lw=0.9)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, t, ha='center', va='center', fontsize=fs, weight=weight)

    def ar(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle='-|>', mutation_scale=10, color=edge, lw=0.9, shrinkA=1, shrinkB=1))
    box(0.16, 4.36, 6.15, 0.75, 'Frozen LLM  |  12 views from 3 layers × 4 pooling rules', blue, 10, 'bold')
    box(6.78, 4.36, 3.03, 0.75, 'Probe bank for each view\n2 families × 3 estimators', green, 9)
    box(0.16, 2.98, 3.0, 0.82, 'Generic coordinates\n4,096 per view', blue)
    box(3.5, 2.98, 3.0, 0.82, 'Rhetorical projection\nSVD row space, rank 6', green)
    box(6.84, 2.98, 2.97, 0.82, 'Matched projections\nRank-six PCA and random', yellow, 9.2)
    ax.plot([1.65, 8.31], [4.1, 4.1], color=edge, lw=0.9)
    ax.plot([3.24, 3.24], [4.33, 4.1], color=edge, lw=0.9)
    for x in [1.65, 5, 8.31]:
        ar((x, 4.1), (x, 3.83))
    ar((7.1, 4.33), (5.75, 3.83))
    box(0.16, 1.92, 9.65, 0.62, 'Training-centred, trace-normalised kernels averaged across 12 views', grey, 10)
    for x in [1.65, 5, 8.31]:
        ar((x, 2.95), (x, 2.57))
    box(0.16, 0.79, 3.0, 0.67, 'Standalone selection\n$K_G$, $K_R$, $K_P$, $K_{rnd}$', grey)
    box(3.5, 0.79, 3.0, 0.67, 'Rhetorical augmentation\n$K_G + 0.25K_R$', green, 9.5, 'bold')
    box(6.84, 0.79, 2.97, 0.67, 'Matched augmentation\n$K_G + 0.25K_P$', yellow)
    for x in [1.65, 5, 8.31]:
        ar((x, 1.89), (x, 1.49))
    ax.plot([1.65, 8.31], [0.54, 0.54], color=edge, lw=0.9)
    for x in [1.65, 5, 8.31]:
        ax.plot([x, x], [0.76, 0.54], color=edge, lw=0.9)
    ar((5, 0.54), (5, 0.34))
    box(0.98, -0.01, 8.04, 0.31, 'Identical kernel SVM for premise and news veracity discrimination', blue, 9.3, 'bold')
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    for ext in ['png', 'pdf', 'svg']:
        fig.savefig(output / f'figure_01.{ext}', dpi=300 if ext == 'png' else None, bbox_inches='tight', pad_inches=0.06)
from html.parser import HTMLParser

class TextExtractor(HTMLParser):

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.suppressed = 0

    def handle_starttag(self, tag, attrs):
        if tag in {'script', 'style'}:
            self.suppressed += 1
        elif tag in {'p', 'div', 'br', 'li', 'h1', 'h2', 'h3'}:
            self.parts.append(' ')

    def handle_endtag(self, tag):
        if tag in {'script', 'style'}:
            self.suppressed = max(0, self.suppressed - 1)
        elif tag in {'p', 'div', 'li'}:
            self.parts.append(' ')

    def handle_data(self, data):
        if not self.suppressed:
            self.parts.append(data)

def body_text(value):
    if not isinstance(value, str):
        return ''
    if not re.search('<[A-Za-z/][^>]*>', value):
        return value
    parser = TextExtractor()
    parser.feed(value)
    parser.close()
    return ' '.join(''.join(parser.parts).split())
DATA_DIRECTORY = None
ASSET_DIRECTORY = None

def input_identity():
    return hash_bytes(stable_json({'design': {p.name: sha_file(p) for p in sorted((PACKAGE / 'data').glob('*.json'))}, 'probe_parameters': sha_file(ASSET_DIRECTORY / 'inputs/probe_parameters.json')}))

def fetch_source(directory, sha):
    manifest = {r['sha256']: r for r in load_json(PACKAGE / 'data/source_acquisition.json')}
    record = manifest[sha]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / sha
    if not path.exists():
        tmp = path.with_suffix('.partial')
        try:
            with urllib.request.urlopen(record['url'], timeout=180) as src, tmp.open('wb') as out:
                shutil.copyfileobj(src, out)
            assert sha_file(tmp) == sha and tmp.stat().st_size == record['bytes']
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    assert sha_file(path) == sha and path.stat().st_size == record['bytes']
    return path

def reconstruct_input_design(directory, assets):
    from transformers import AutoTokenizer
    directory = Path(directory)
    d = {p.stem: load_json(p) for p in (PACKAGE / 'data').glob('*.json')}
    d['probe_parameters'] = load_json(assets / 'inputs/probe_parameters.json')
    snapshots = acquire_models(d)
    tokenizers = {k: AutoTokenizer.from_pretrained(str(p), local_files_only=True, trust_remote_code=False, use_fast=True) for k, p in snapshots.items()}

    def csv_rows(sha):
        with fetch_source(directory, sha).open(encoding='utf-8-sig', newline='') as f:
            return list(csv.DictReader(f))
    false_train = csv_rows('2aa13cf9dd1fb7751de17a59e83a225d3cc50eb263b32697d97f97968a9c160f')
    false_test = csv_rows('8983aa5054982b88be37cbc7ce3fd9c9faeb56fd1481da01f51a806dac110624')
    crepe = [json.loads(line) for line in fetch_source(directory, '4fc58fd4512ea34f57d12c6763a62f819bb07d008d783047f8add060e3427002').read_text().splitlines() if line.strip()]
    aver_train = load_json(fetch_source(directory, 'ae5eda7c42ddf1695ef185a7ba1bc716928f5adf57103e4f78aae5f9afe00f9c'))
    aver_dev = load_json(fetch_source(directory, '499793726b4a5406780928a3d9dedc48d6dd53de778f22437d129cacdb08e300'))
    with zipfile.ZipFile(fetch_source(directory, '86b432f5d80ca67ed124263440cc74e811054f7534dbdd41b39ea8bd831ce13a')) as z:
        members = [z.read(n) for n in z.namelist() if not n.endswith('/') and (not n.startswith('__MACOSX/'))]
        valid = [b for b in members if hash_bytes(b) == '067d5549fbd30f735ed197915712d89b7e99fba4690d9192b9f008c0e26b8e44']
        assert len(valid) == 1
        buzz = [row for row in csv.reader(io.StringIO(valid[0].decode('utf-8-sig'), newline=''), delimiter='\t') if any((v.strip() for v in row))]
    assert len(false_test) == 1374 and len(aver_dev) == 500 and (len(buzz) == 1380)

    def bounded_prefix(text):

        def counts(v):
            return {k: len(t.encode(v, add_special_tokens=True)) for k, t in tokenizers.items()}
        if max(counts(text).values()) <= 512:
            return text
        words = text.split()
        lo, hi = (0, len(words))
        while lo < hi:
            middle = (lo + hi + 1) // 2
            candidate = ' '.join(words[:middle])
            if max(counts(candidate).values()) <= 512:
                lo = middle
            else:
                hi = middle - 1
        return ' '.join(words[:lo])

    def materialise(r, raw):
        assert digest_text(raw) == r.get('source_text_sha256', r.get('text_sha256'))
        text = bounded_prefix(raw) if 'token_counts' in r else raw
        assert digest_text(text) == r['input_sha256'], r['key']
        if 'token_counts' in r:
            assert {k: len(t.encode(text, add_special_tokens=True)) for k, t in tokenizers.items()} == r['token_counts']
            assert (raw != text) == r['truncated']
        r['input_text'] = text
    for row, r in zip(d['development_membership'], d['development_model_inputs']):
        assert row['key'] == r['key']
        n = row['original_row_index']
        raw = aver_train[n]['claim'] if row['collection'] == 'AVeriTeC' else body_text(buzz[n][3])
        assert digest_text(raw) == row['text_sha256']
        materialise(r, raw)
    for r in d['evaluation_model_inputs']:
        i = r['original_row_index']
        raw = false_test[i]['question'] if r['collection'] == 'FalseQA' else aver_dev[i]['claim'] if r['collection'] == 'AVeriTeC' else body_text(buzz[i][3])
        materialise(r, raw)
    for rr in [d['premise_inputs']] + [rows for panel in d['panel_inputs'].values() for rows in panel.values()]:
        for r in rr:
            materialise(r, (false_train if r['dataset'] == 'FalseQA' else crepe)[r['row_index']]['question'])
    assert len(d['development_membership']) == 2388 and len(d['evaluation_model_inputs']) == 2009 and (len(d['probe_parameters']) == 144)
    return d

def synthetic_membership(archive):
    assert sha_file(archive) == SYNTHETIC_CORPUS_SHA256, "Synthetic corpus archive checksum mismatch."
    inventory = load_json(PACKAGE / 'data/synthetic_corpus_inventory.json')
    design = load_json(PACKAGE / 'data/synthetic_design.json')
    report = load_json(PACKAGE / 'data/sampling_report.json')
    assert len(inventory) == 96 and len(design['selected_corpora']) == 30
    sampled = []

    def normalise(s):
        return re.sub('\\s+', ' ', unicodedata.normalize('NFKC', s).casefold()).strip()

    def qmark(s):
        return int('?' in s or '？' in s)
    with zipfile.ZipFile(archive) as z:
        entries = {n.removeprefix('fgp-distortion/generated/'): n for n in z.namelist() if n.startswith('fgp-distortion/generated/') and n.endswith('.json')}
        for r in inventory:
            raw = z.read(entries[r['path']])
            assert hash_bytes(raw) == r['sha256'], r['path']
        for r in design['selected_corpora']:
            texts = json.loads(z.read(entries[r['path']]))['headlines']
            if 'corpus_id' in r:
                cid = r['corpus_id']
            else:
                cid = f"{r['generator']}--{r['condition']}--{r['corpus_index']}"
            unique = {}
            for i, s in enumerate(texts):
                unique.setdefault(digest_text(normalise(s)), i)
            definitions = [('occurrence', list(range(len(texts))), 32), ('unique_normalised', list(unique.values()), 32), ('question_mark_0', [i for i, s in enumerate(texts) if not qmark(s)], 16), ('question_mark_1', [i for i, s in enumerate(texts) if qmark(s)], 16)]
            for panel, indices, n in definitions:
                rec = next((v for v in report if v['corpus_id'] == cid and v['panel'] == panel))
                assert rec['length_rejections_before_selection_completed'] == 0 and len(indices) == rec['candidate_population']
                selected = sorted(indices, key=lambda i: digest_text(f'20261218|{cid}|{panel}|{i}'))[:n]
                assert len(selected) == rec['selected']
                for i in selected:
                    s = texts[i]
                    exact = digest_text(s)
                    sampled.append({'corpus_id': cid, 'generator': r['generator'], 'condition': r['condition'], 'corpus_index': r['corpus_index'], 'panel': panel, 'original_row_index': i, 'key': 'synthetic-' + exact, 'exact_text_sha256': exact, 'normalised_text_sha256': digest_text(normalise(s)), 'question_mark': qmark(s), 'characters': len(s), 'word_tokens': len(re.findall('\\w+', s)), 'future_confirmation_eligible': False})
    assert len(sampled) == 2843 and len({r['key'] for r in sampled}) == 2598
    assert hash_bytes(json.dumps(sampled, indent=2, ensure_ascii=False, allow_nan=False).encode('utf-8')) == design['sample_membership_sha256']
    return sampled

def verify_synthetic(membership, assets):
    design = load_json(PACKAGE / 'data/synthetic_design.json')
    labels = np.asarray([r['label'] for r in design['reference_membership']])
    qmarks = np.asarray([r['contains_question_mark'] for r in design['reference_membership']])
    lookup = {k: i for i, k in enumerate(sorted({r['key'] for r in membership}))}
    groups = defaultdict(list)
    for r in membership:
        groups[r['corpus_id'], r['panel']].append(r)
    checked = 0
    for model in ('Qwen', 'Llama'):
        p = assets / 'synthetic' / model
        src = np.load(p / 'source_scores.npy', allow_pickle=False)
        ss = np.load(p / 'synthetic_direction_scores.npy', allow_pickle=False)
        rs = np.load(p / 'reference_direction_scores.npy', allow_pickle=False)
        assert src.shape == (467, 168) and ss.shape == (2598, 168) and (rs.shape == (512, 168))
        sz = (ss - src.mean(axis=0)) / src.std(axis=0)
        rz = (rs - src.mean(axis=0)) / src.std(axis=0)
        assert np.allclose(sz[:, :72].mean(axis=1), np.load(p / 'synthetic_ensemble_scores.npy', allow_pickle=False), rtol=1e-10, atol=1e-10)
        for row in load_json(p / 'corpus_distances.json'):
            selected = groups[row['corpus_id'], row['panel']]
            idx = [lookup[r['key']] for r in selected]
            fraction = np.mean([r['question_mark'] for r in selected])
            assert fraction == row['question_mark_fraction']
            for label in (0, 1):
                w = np.zeros(512)
                for flag, f in ((0, 1 - fraction), (1, fraction)):
                    mask = (labels == label) & (qmarks == flag)
                    assert mask.sum() == 128
                    w[mask] = f / 128
                result = synthetic_distances__distances(sz, rz, idx, w)
                ref = row[f'reference_label_{label}']
                for name in ('ensemble_Wasserstein', 'ensemble_mean_difference', 'per_direction_Wasserstein'):
                    assert np.allclose(result[name], ref[name], atol=1e-10, rtol=1e-09), (model, row['corpus_id'], row['panel'], label, name)
                    checked += np.size(result[name])
    return {'corpus_panel_comparisons': 234, 'direction_and_ensemble_values_verified': int(checked), 'generic_centroid_distances_recomputed': False}

def verify_checksums(root):
    count = 0
    for line in (root / 'checksums.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        p = root / name
        assert p.is_file() and sha_file(p) == digest, name
        count += 1
    return count

def verify_archived(assets, output):
    verify_checksums(PACKAGE)
    verify_checksums(assets)
    records, values = verify_heldout()
    result = {'transfer': verify_transfer(), 'heldout': {'prediction_records': len(records), 'metrics_recomputed_from_scores': len(values)}, 'arithmetic': verify_saved_metric_arithmetic(values), 'pairs_and_domains': verify_pairs_and_domains(records), 'bootstrap': verify_distributions(assets / 'bootstrap/final_distributions.npz'), 'synthetic': verify_synthetic(load_json(PACKAGE / 'data/synthetic_membership.json'), assets)}
    atomic_json(output, result)
    print(json.dumps(result, indent=2))

def cli():
    global MODE, BASE, DATA_DIRECTORY, ASSET_DIRECTORY
    parser = argparse.ArgumentParser(description='Rhetorical subspace kernels')
    parser.add_argument('mode', choices=['check', 'verify', 'figures', 'tables', 'synthetic', 'selftest', 'fresh-core', 'preflight'])
    parser.add_argument('--assets', type=Path, default=PACKAGE.parent / 'rhetorical-subspace-kernels-data')
    parser.add_argument('--output', type=Path, default=Path('reproduction_output'))
    parser.add_argument('--original-data', type=Path)
    parser.add_argument('--synthetic-corpus', type=Path, help='Local copy of the versioned Zenodo corpus archive; downloaded automatically if omitted.')
    args = parser.parse_args()
    BASE = args.output.resolve()
    ASSET_DIRECTORY = args.assets.resolve()
    if args.mode == 'selftest':
        selftest()
        return
    if args.mode == 'check':
        print(json.dumps({'core_files': verify_checksums(PACKAGE), 'asset_files': verify_checksums(ASSET_DIRECTORY)}))
        return
    if args.mode == 'verify':
        verify_archived(ASSET_DIRECTORY, BASE / 'verification.json')
        return
    if args.mode == 'synthetic':
        verify_checksums(PACKAGE)
        verify_checksums(ASSET_DIRECTORY)
        corpus = args.synthetic_corpus if args.synthetic_corpus is not None else fetch_source(BASE / 'source_data', SYNTHETIC_CORPUS_SHA256)
        membership = synthetic_membership(corpus)
        assert membership == load_json(PACKAGE / 'data/synthetic_membership.json')
        result = verify_synthetic(membership, ASSET_DIRECTORY)
        atomic_json(BASE / 'synthetic_verification.json', result)
        print(json.dumps(result))
        return
    if args.mode == 'tables':
        generate_tables(BASE)
        return
    if args.mode == 'figures':
        BASE.mkdir(parents=True, exist_ok=True)
        plot_framework(BASE)
        plot_effects(BASE)
        plot_diagnostics(BASE)
        return
    DATA_DIRECTORY = args.original_data.resolve() if args.original_data else None
    if args.mode == 'fresh-core':
        assert DATA_DIRECTORY is not None, 'Supply --original-data.'
    MODE = 'fresh' if args.mode == 'fresh-core' else 'preflight'
    run_fresh()

def generate_tables(destination):
    destination.mkdir(parents=True, exist_ok=True)
    experimental = ROOT / 'results/experimental'
    statistical = ROOT / 'results/statistical'

    def e(stem):
        return read(experimental / (stem + '.csv'))

    def st(stem):
        return read(statistical / (stem + '.csv'))

    def display(value):
        return {'rhetorical': 'R', 'generic': 'G', 'PCA': 'P', 'generic_plus_rhetorical': 'G+R', 'generic_plus_PCA': 'G+P', 'random_median': 'Rnd', 'TFIDF': 'TF-IDF', 'lexical_generic': 'Lexical + G', 'lexical_generic_plus_rhetorical': 'Lexical + G + R'}.get(value, value)

    def f4(v):
        return f'{v:.4f}'

    def p2(v):
        return f'{v * 100:+.2f}'

    def ci(r):
        return f'[{100 * r.lower_95:.2f}, {100 * r.upper_95:.2f}]'

    def contrast(r):
        return display(r.system) + ' vs ' + display(r.comparator)

    def pv(p):
        return f'{p:.5f}' if pd.notna(p) else 'NE'

    def write(n, rows):
        ref = next((ROOT / 'tables').glob(f'table_{n:02d}_*.csv'))
        with ref.open(newline='', encoding='utf-8') as f:
            headers = next(csv.reader(f))
        with (destination / ref.name).open('w', newline='', encoding='utf-8') as f:
            w = csv.writer(f)
            w.writerow(headers)
            w.writerows(rows)
    m = e('1_populations').set_index('Population')

    def counts(k):
        r = m.loc[k]
        return f'{r.Negative:,}/{r.Positive:,}'
    rows = [[a, counts(b), counts(c), f"{m.loc[c, 'Total']:,}"] for a, b, c in [('CREPE → FalseQA', 'CREPE training', 'FalseQA held out'), ('AVeriTeC', 'AVeriTeC training', 'AVeriTeC held out'), ('BuzzfeedUSE', 'BuzzfeedUSE training', 'BuzzfeedUSE held out')]]
    n = len(REFERENCE_PLAN['development_panels']['CREPE_to_FalseQA']['train'])
    rows.append(['Reciprocal transfer (for each direction)', f'{n} total', f'{n} total', n])
    write(1, rows)
    order = ['Surface', 'TF-IDF', 'Random median', 'PCA', 'Generic', 'Rhetorical', 'Generic + PCA', 'Generic + R', 'Lexical-generic', 'Lexical-generic + R']
    labels = dict(zip(order, ['Surface', 'TF-IDF', 'Rnd median', 'P', 'G', 'R', 'G+P', 'G+R', 'Lexical + G', 'Lexical + G + R']))
    for n, k in [(2, 'A1_complete_auc'), (3, 'A2_complete_ap')]:
        m = e(k)
        rnd = m[m.System.str.match('Random [1-8]')].iloc[:, 1:].median(axis=0)
        if 'Random median' not in set(m.System):
            m.loc[len(m)] = ['Random median', *rnd]
        write(n, [[labels[v], *[f4(x) for x in m.loc[m.System == v].iloc[0, 1:]]] for v in order])
    write(4, [[r.Model, 'R−' + display(r.Comparator), f'{r.Difference_pp:+.2f}', f'[{r.Descriptive_95_lower_pp:.2f}, {r.Descriptive_95_upper_pp:.2f}]', f'{r.Adjusted_lower_pp:+.2f}'.replace('-', '−')] for r in e('4_primary_contrasts').itertuples()])
    mc = st('metric_contrasts')

    def sel(df, **kw):
        for k, v in kw.items():
            df = df[df[k] == v]
        assert len(df) == 1, (kw, len(df))
        return next(df.itertuples())
    rows = []
    for model in ['Qwen', 'Llama']:
        for c, label in [('generic', 'G+R−G'), ('generic_plus_PCA', '(G+R)−(G+P)')]:
            rr = [sel(mc, population='FalseQA', model=model, system='generic_plus_rhetorical', comparator=c, metric='AUROC' if k == 0 else 'average_precision') for k in range(2)]
            rows.append([model, label, *[f'{100 * r.estimate:.2f} ' + ci(r) for r in rr]])
    write(5, rows)
    write(6, [[r.model, contrast(r), f'{r.target_only_strict_win}/{r.comparator_only_strict_win}', p2(r.estimate) + ' ' + ci(r), pv(r.p_holm), pv(r.mcnemar_p_holm)] for r in st('pair_complementarity').itertuples()])
    write(7, [[r.model, r.population_B, contrast(r), p2(r.advantage_A), p2(r.advantage_B), p2(r.estimate) + ' ' + ci(r), pv(r.p_holm)] for r in st('cross_task_interactions').itertuples()])
    m = read(ROOT / 'results/reconstruction/independent_prediction_metrics.csv')
    rows = []
    for model in ['Qwen', 'Llama']:
        for direct in ['CREPE_to_FalseQA', 'FalseQA_to_CREPE']:
            rows.append([model, direct.replace('_to_', ' → '), *[f4(sel(m, model=model, population=direct, metric='AUROC', system=v).independent_value) for v in ['generic', 'PCA', 'rhetorical']]])
    write(8, rows)
    rows = []
    d = st('directional_interactions')
    for model in ['Qwen', 'Llama']:
        for c in ['generic', 'PCA']:
            r = sel(d, model=model, comparator=c)
            rows.append([model, 'R−' + display(c), p2(r.advantage_A), p2(r.advantage_B).replace('-', '−'), f'{100 * r.estimate:.2f} ' + ci(r), pv(r.p_holm).removeprefix('0')])
    write(9, rows)
    rows = []
    d = e('S1_layer_pooling')
    for model in ['Qwen', 'Llama']:
        for direct in ['CREPE_to_FalseQA', 'FalseQA_to_CREPE']:
            m = d[(d.model == model) & (d.direction == direct)]
            rows.append([model, direct.replace('_to_', ' → '), *[f'{sum(m[c] > 0)}/12; {m[c].min():+.2f} to {m[c].max():+.2f}' for c in ['rhetorical_minus_generic_pp', 'rhetorical_minus_PCA_pp', 'rhetorical_minus_random_median_pp']]])
    write(10, rows)
    write(11, [[r.Model, f'{r.Target_loss_pp:.2f}', f'{r.Excess_vs_random_pp:.2f} [{r.Random_lower_pp:.2f}, {r.Random_upper_pp:.2f}]', f'{r.Excess_vs_PCA_pp:.2f} [{r.PCA_lower_pp:.2f}, {r.PCA_upper_pp:.2f}]'] for r in e('6_representation_removal').itertuples()])
    write(12, [[r.Model, r.Target, f4(r.Baseline_AUROC), f'{r.Target_loss_pp:+.2f}', f'{r.Excess_margin_loss_vs_random:+.4f} [{r.Lower:.4f}, {r.Upper:.4f}]'] for r in e('7_native_interventions').itertuples()])
    names = {'AVeriTeC_factchecker_domain_CV': 'AVeriTeC fact-checker CV', 'AVeriTeC_group_CV': 'AVeriTeC group CV', 'BuzzfeedUSE_publisher_proxy_CV': 'Buzzfeed publisher-proxy CV', 'CREPE_to_AVeriTeC': 'CREPE → AVeriTeC', 'FalseQA_to_AVeriTeC': 'FalseQA → AVeriTeC'}
    write(13, [[names[r[0]], r[1], *[f4(v) for v in r[2:]]] for r in e('5_veracity_development').itertuples(index=False, name=None)])
    rows = []
    d = e('S6_domain_decomposition')
    for dataset in ['AVeriTeC', 'BuzzfeedUSE']:
        for system in ['TFIDF', 'generic', 'rhetorical', 'PCA', 'generic_plus_rhetorical']:
            vals = []
            for model in ['Qwen', 'Llama']:
                r = sel(d, dataset=dataset, model=model, system=system)
                vals.extend([f4(r.pooled_AUROC_known_domains), f4(r.within_domain_AUROC), f4(r.between_domain_AUROC)])
            rows.append([dataset, display(system), *vals])
    write(14, rows)
    rows = []
    d = e('S8_screening_metrics')
    for model in ['Qwen', 'Llama']:
        for system in ['TFIDF', 'generic', 'PCA', 'rhetorical', 'generic_plus_PCA', 'generic_plus_rhetorical', 'lexical_generic', 'lexical_generic_plus_rhetorical']:
            rr = d[(d.dataset == 'BuzzfeedUSE') & (d.model == model) & (d.system == system)]
            if rr.empty or (system == 'TFIDF' and model == 'Llama'):
                continue
            r = rr.iloc[0]
            rows.append(['Shared' if system == 'TFIDF' else model, display(system), *[f4(r[k]) for k in ['AUROC', 'average_precision', 'standardised_partial_AUROC_FPR_0.10', 'expected_precision_top_10_percent']]])
    write(15, rows)
    cc = st('corrected_sensitivity')
    rows = []
    chosen = [(f'Qwen FalseQA {display(s)} vs {display(c)} (AUROC)', sel(mc, population='FalseQA', model='Qwen', system=s, comparator=c, metric='AUROC')) for s, c in [('rhetorical', 'generic'), ('rhetorical', 'PCA'), ('generic_plus_rhetorical', 'generic'), ('generic_plus_rhetorical', 'generic_plus_PCA')]]
    chosen.extend([('Qwen FalseQA–AVeriTeC R vs G interaction', sel(st('cross_task_interactions'), model='Qwen', population_B='AVeriTeC', system='rhetorical', comparator='generic')), ('Qwen reciprocal R vs P interaction', sel(st('directional_interactions'), model='Qwen', comparator='PCA'))])
    for label, r in chosen:
        a, b = [sel(cc, bootstrap_key=r.bootstrap_key, target_power=x) for x in (0.8, 0.9)]
        rows.append([label, f'{a.planning_alpha:.6f}', f'{a.minimum_detectable_effect_pp:.1f}', f'{b.minimum_detectable_effect_pp:.1f}'])
    write(16, rows)
    reg = st('evidence_register')
    rows = []
    for family in FAMILIES:
        d = reg[reg.family == family]
        counts = d.classification.value_counts()
        rows.append([family.replace('_', ' '), len(d), counts.get('SUPPORTED_WITH_QUALIFICATIONS', 0), counts.get('UNRESOLVED', 0), counts.get('NON_ESTIMABLE', 0)])
    rows.append(['Total', *[sum((int(r[i]) for r in rows)) for i in range(1, 5)]])
    write(17, rows)
    write(18, [[r[0], r[1], *[f4(v) for v in r[2:]]] for r in e('B1_synthetic_distributions').itertuples(index=False, name=None)])
    d = e('S10_synthetic_extended')
    d = d[(d.generator == 'Qwen2.5') & (d.panel == 'occurrence') & d.condition.isin(['naive', 'full'])]
    write(19, [[r.model, {'naive': 'Unrestricted', 'full': 'Full constraints'}[r.condition], *[f4(v) for v in [r.distance_to_label_1_reference, r.generic_distance_to_label_1_reference, r.frozen_direction_distance, r.random_direction_distance]]] for r in d.itertuples()])
    print('Generated 19 manuscript tables.')
if __name__ == '__main__':
    cli()
