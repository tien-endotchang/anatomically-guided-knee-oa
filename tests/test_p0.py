import unittest
import json
from unittest.mock import patch
from pathlib import Path
import tempfile
import numpy as np
import torch
from kneeoa.methods.ours.model import BagBatchNorm2d, build_model, set_eval_bn


class TestP0(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        torch.set_num_threads(2)

    def test_population_moments_and_activation_derivative(self):
        bn = BagBatchNorm2d(3).double().eval()
        set_eval_bn(bn,'per_knee')
        bn.n_bags = 2
        x = torch.randn(2,41,3,4,4,dtype=torch.double,requires_grad=True)
        y = bn(x.flatten(0,1)).view_as(x)
        var, mean = torch.var_mean(x,dim=(1,3,4),unbiased=False,keepdim=True)
        ref = (x-mean)/torch.sqrt(var+bn.eps)
        torch.testing.assert_close(y,ref)
        grad = torch.autograd.grad(y[0,0].sum(),x)[0]
        torch.testing.assert_close(grad,torch.autograd.grad(ref[0,0].sum(),x)[0])
        self.assertGreater(grad[0,1:].abs().max().item(),0)
        self.assertEqual(grad[1].abs().max().item(),0)

    def test_full_models_order_buffers_dropout_and_independence(self):
        for task in ['kl','kl_oarsi']:
            model=build_model(task).eval()
            bags=list(torch.randn(16,41,1,16,16))
            before={k:v.clone() for k,v in model.state_dict().items()}
            def forward(mode,batch):
                z=set_eval_bn(model,mode)(batch)[0]
                return z if task=='kl' else torch.cat(list(z.values()),1)
            with torch.no_grad():
                running=forward('running',bags)
                knee=forward('per_knee',bags)
                single=forward('per_knee',bags[:1])
                torch.testing.assert_close(knee[:1],single,atol=2e-5,rtol=1e-5)
                torch.testing.assert_close(knee,forward('per_knee',bags[::-1]).flip(0),atol=2e-5,rtol=1e-5)
                torch.testing.assert_close(running,forward('running',bags),atol=0,rtol=0)
                torch.testing.assert_close(knee,forward('per_knee',bags),atol=0,rtol=0)
                self.assertFalse(torch.allclose(running,knee))
            self.assertFalse(any(l.training for l in model.modules()))
            for name,value in model.state_dict().items():
                self.assertTrue(torch.equal(value,before[name]))
            for layer in model.modules():
                if isinstance(layer,BagBatchNorm2d):
                    layer.train()
            with torch.no_grad():
                torch.testing.assert_close(single,forward('running',bags[:1]),atol=2e-5,rtol=1e-5)

    def test_training_mode_is_unchanged(self):
        bn=BagBatchNorm2d(3)
        bn.n_bags=2
        x=torch.randn(82,3,4,4)
        a=bn(x)
        b=set_eval_bn(bn,'per_knee')(x)
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(int(bn.num_batches_tracked),4)
        with self.assertRaises(ValueError):
            set_eval_bn(bn,'other')

    def test_reject_mixed_checkpoints_and_predictions(self):
        from kneeoa.methods.ours import p0
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train, pred = root/'train', root/'oai'
            train.mkdir()
            pred.mkdir()
            inventory = {}
            checkpoints = []
            for i in range(1, 6):
                name = f'best_model_avg_kappa_fold{i}.pth'
                meta = train/(name+'.json')
                meta.write_text(json.dumps(dict(epoch=i, validation_qwk=.7)))
                inventory[meta.name] = p0.sha(meta)
                checkpoints.append(dict(file=name, epoch=i, validation_qwk=.7))
                (pred/f'test_pred_fold{i}.npz').write_bytes(b'test')
            stamp = train/'completed.json'
            stamp.write_text(json.dumps(inventory))
            report = dict(task='kl_oarsi', dataset='oai', selection='avg', checkpoints=checkpoints,
                          protocol_sha256=p0.PORTABLE_SHA256, training_config=dict(inference_bn='per_knee'))
            def save():
                (pred/'metrics.json').write_text(json.dumps(report))
                files = {f.name:p0.sha(f) for f in pred.iterdir() if f.name != 'completed.json'}
                inputs = dict(dataset='oai', task='kl_oarsi', labels='kl_oarsi',
                              protocol=p0.PORTABLE_SHA256, train_sha256=p0.sha(stamp))
                (pred/'completed.json').write_text(json.dumps(dict(files=files, inputs=inputs)))
            def verify():
                return p0.verify_archive(root, 'kl_oarsi', 'oai')
            save()
            with self.assertRaisesRegex(ValueError, 'inventory'):
                verify()
            with patch.dict(p0.TRAIN, kl_oarsi=p0.sha(stamp)):
                self.assertEqual(verify()['training'], inventory)
                (pred/'test_pred_fold1.npz').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'Changed'):
                    verify()
                report['training_config']['inference_bn'] = 'running'
                save()
                with self.assertRaisesRegex(ValueError, 'metadata'):
                    verify()
                report['training_config']['inference_bn'] = 'per_knee'
                checkpoints[0]['epoch'] = 99
                save()
                with self.assertRaisesRegex(ValueError, 'checkpoint'):
                    verify()

    def test_missing_eval_metadata_never_falls_back_for_p0(self):
        from kneeoa.data.cv_protocol import digest
        from kneeoa.methods.ours.inference_k_fold import load_fold
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'config.json').write_text(json.dumps(dict(inference_bn='per_knee')))
            ck = root/'best_model_kl_kappa_fold1.pth'
            ck.touch()
            record = dict(fold=0, protocol_sha256=digest({}), selection_metric='kappa',
                          validation_metrics={'kl': {'kappa': .5}})
            for name in (ck.name+'.json', 'training_complete_fold1.json'):
                (root/name).write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'inference BN'):
                load_fold(root, {}, 0, 'kl', 'kl', 'cpu')

    def test_classification_review_excludes_old_anatomy(self):
        from kneeoa.reporting.manuscript import review
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'figures').mkdir()
            review(path, [], [], [], False)
            text = (path/'Review.tex').read_text()
            self.assertIn('Figure_5', text)
            self.assertNotIn('Figure_6', text)
            self.assertNotIn('Table_IV', text)
            self.assertIn(r'\end{document}', text)
