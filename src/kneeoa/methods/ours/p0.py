"""P0 identity shared by inference, attribution and the CPU-only paper build."""
import hashlib
import json
from math import isclose

from kneeoa.data.cv_protocol import PORTABLE_SHA256

GRADCAM_LAYER = 'conv_block3[1]:post_bn_pre_relu'


def attribution_inputs(runs):
    return {'gradcam_layer': GRADCAM_LAYER, 'runs': runs}


# SHA-256 of each locked training file inventory, independent of its location.
TRAIN = {
    'kl': '7cd937240bd675ef1f68d543ed44c160988556fc4d4ef56f68f9bb98a23e8a26',
    'kl_oarsi': '8b9597354e63f6acf3294b5b2f2b48341a5803fe6e9f1aea83a6f55bd5e79f0a',
}
PRIMARY = {'kl': 'kl', 'kl_oarsi': 'avg'}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_text())


def inventory(train, task):
    marker = train / 'completed.json'
    if sha(marker) != TRAIN[task]:
        raise ValueError(f'{task}: expected locked P0 training inventory')
    return read(marker)


def verify_files(root, files):
    for name, expected in files.items():
        if sha(root / name) != expected:
            raise ValueError(f'Changed P0 artifact: {name}')


def verify_archive(root, task, dataset):
    """Verify a P0 task folder without importing torch or deserializing weights."""
    train, pred = root / 'train', root / dataset
    hashes = inventory(train, task)
    verify_files(train, hashes)
    marker = read(pred / 'completed.json')
    inputs = marker['inputs']
    labels = task if dataset == 'oai' else 'kl'
    expected = dict(dataset=dataset, task=task, labels=labels, protocol=PORTABLE_SHA256,
                    train_sha256=TRAIN[task])
    files = marker['files']
    if (any(inputs.get(k) != v for k, v in expected.items())
            or set(files) != {'metrics.json', *(f'test_pred_fold{i}.npz' for i in range(1, 6))}):
        raise ValueError('Prediction inventory does not match P0')
    verify_files(pred, files)
    report = read(pred / 'metrics.json')
    mode = report.get('training_config', {}).get('inference_bn', report.get('eval_bn'))
    if (mode != 'per_knee' or report.get('eval_bn', mode) != mode
            or report['protocol_sha256'] != PORTABLE_SHA256 or report['task'] != task
            or report['dataset'] != dataset or report['selection'] != PRIMARY[task]
            or len(report['checkpoints']) != 5):
        raise ValueError('Incompatible P0 inference metadata')
    for f, item in enumerate(report['checkpoints'], 1):
        name = f'best_model_{PRIMARY[task]}_kappa_fold{f}.pth'
        meta = read(train / (name + '.json'))
        if (item['file'] != name or item['epoch'] != meta['epoch']
                or not isclose(item['validation_qwk'], meta['validation_qwk'], abs_tol=1e-10)):
            raise ValueError(f'Wrong P0 checkpoint for fold {f}')
    return dict(training=hashes, predictions=files)
