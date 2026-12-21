import unittest

import torch
from learning.experiments import continuation as c


class Continuation(unittest.TestCase):
    def test_budget_and_merge(self):
        torch.set_num_threads(1)
        start=c.Decoder(32,6,32)
        x=torch.randint(256,(4,33))
        counts=[]
        for arm in c.ARMS:
            model=c.adapt(start,arm)
            torch.testing.assert_close(model(x),start(x))
            counts.append(sum(p.numel() for p in model.parameters() if p.requires_grad))
            c.train(model,[x],.001,[1],lambda m: m(x).item())
            merged=c.predictor(model)
            torch.testing.assert_close(model(x),merged(x))
            self.assertEqual(merged.state_dict().keys(),start.state_dict().keys())
        self.assertEqual(counts[-2:], [12288,12288])
        self.assertGreater(counts[0],counts[1])
