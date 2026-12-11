import unittest
import numpy as np
from src.part3.extension_scores import edge_diffusion,appearance_distance,peak_preserving_diffusion,local_window_score


class ExtensionTests(unittest.TestCase):
    def test_window_score_rewards_adjacent_responses_without_mutating_map(self):
        separate=np.zeros((6,6));separate[0,0]=separate[0,5]=separate[5,0]=separate[5,5]=1
        adjacent=np.zeros((6,6));adjacent[2:4,2:4]=1
        before=adjacent.copy()
        self.assertEqual(local_window_score(separate),.25)
        self.assertEqual(local_window_score(adjacent),1.)
        np.testing.assert_array_equal(adjacent,before)
        for invalid in [np.zeros((1,4)),np.array([[0,1],[2,np.nan]])]:
            with self.assertRaises(ValueError):local_window_score(invalid)

    def test_constant_foreground_and_isolated_patch_remain_constant(self):
        f=np.ones((3,4,1),dtype='float32');s=np.full((3,4),.3,dtype='float32');m=np.ones((3,4),bool)
        np.testing.assert_allclose(edge_diffusion(s,f,m),s)
        m[:]=False;m[1,2]=True
        out=edge_diffusion(s,f,m)
        self.assertEqual(out[1,2],s[1,2]);self.assertEqual(np.count_nonzero(out),1)

    def test_mask_prevents_background_propagation_and_no_wraparound(self):
        f=np.ones((1,4,1),dtype='float32');s=np.array([[1.,0.,0.,0.]],dtype='float32');m=np.ones((1,4),bool)
        out=edge_diffusion(s,f,m,steps=1)
        self.assertEqual(out[0,-1],0);self.assertGreater(out[0,1],0)
        m[0,1]=False;out=edge_diffusion(s,f,m,steps=2)
        self.assertEqual(out[0,2],0);self.assertEqual(out[0,1],0)

    def test_feature_edge_reduces_diffusion(self):
        s=np.array([[1.,0.,0.]],dtype='float32');m=np.ones((1,3),bool)
        same=np.ones((1,3,1),dtype='float32');opposite=same.copy();opposite[0,0]=-1
        a=edge_diffusion(s,same,m,steps=1);b=edge_diffusion(s,opposite,m,steps=1)
        self.assertLess(b[0,1],a[0,1])

    def test_identical_matched_appearance_scores_zero(self):
        x=np.arange(32,dtype='float32').reshape(4,8)
        np.testing.assert_array_equal(appearance_distance(x,x,np.ones(8)),np.zeros(4))
        self.assertTrue((appearance_distance(x,x+1,np.ones(8))>0).all())

    def test_peak_version_preserves_foreground_scores_and_matches_study(self):
        rng=np.random.default_rng(9)
        f=rng.normal(size=(4,5,3)).astype('float32')
        f/=np.linalg.norm(f,axis=-1,keepdims=True)
        m=rng.random((4,5))>.3
        s=np.where(m,rng.random((4,5)),0).astype('float32')
        out=peak_preserving_diffusion(s,f,m)
        np.testing.assert_array_equal(out,np.maximum(s,edge_diffusion(s,f,m)))
        self.assertTrue((out[m]>=s[m]).all())
        self.assertTrue((out[~m]==0).all())


if __name__=='__main__':unittest.main()
