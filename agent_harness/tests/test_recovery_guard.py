"""Only public readings and synthetic images."""
import json
import unittest
from agent_harness.manipulation import reason,compact,recovery,rig

def frame(seq):
    return dict(seq=seq,data=dict(instruction="inspect shape",xyz_mm=[-66,0,225],opening_mm=35,
        carried=True,hand_pixels=405,remaining=240,regions=[
            dict(id=1,u=500,v=500,width_mm=51,z_hint_mm=50,xyz_mm=[-66,0,50],kind="compact")]))

class Guards(unittest.TestCase):
    def setUp(self):
        rig.configure('floor')

    def test_transport_failure_cannot_be_a_positive(self):
        a=compact.catalog(frame(0)['data'])['grasp_1']
        before=frame(0)
        before['data'].update(opening_mm=78,carried=False)
        mid=frame(1)
        mid['data'].update(opening_mm=72,carried=False)
        after=frame(2)
        after['data'].update(execution=dict(status='blocked'),
            stroke=dict(low_xyz_mm=[-66,0,50],lift_mm=175))
        trace=[dict(frame=x,action=a,options=[a]) for x in (before,mid)]
        self.assertEqual(recovery.export_bank(trace,after),[])
        state=recovery.prepare(trace,after)
        self.assertEqual(state['evidence'][-1]['suspect'],'blocked')
        self.assertFalse(state['evidence'][-1]['hold_supported'])

    def test_counterfactual_exposes_signed_delta(self):
        act=dict(skill='move',args=dict(x=-12,y=51,z=19))
        trial=reason.review([],frame(0),[act])['branches'][0]
        self.assertEqual(trial['delta_mm'],[-12,51,19])
        self.assertEqual(trial['target_mm'],[-78,51,244])

    def test_small_model_no_invented_actions(self):
        req=reason.public([],frame(0),True)
        a=compact.expand('proposal',req,'{"first":"grasp_1","second":"release_1"}')
        req['proposed']=json.loads(a)['options']
        b=compact.expand('selection',req,'{"first":"release_1"}')
        self.assertEqual(reason.choose(b,req['proposed']),1)
        for invalid in ('{"first":"grasp_2"}','{"first":"close"}','{"first":"close","score":1}'):
            with self.assertRaises(ValueError):compact.expand('selection',req,invalid)
        with self.assertRaises(ValueError):
            compact.expand('proposal',req,'{"first":"open","second":"open"}')

    def test_dark_plane_proposals(self):
        import numpy as np
        from agent_harness.manipulation import rgb
        img=np.full((256,256,3),[68,46,33],np.uint8)
        img[115:156,98:120]=[226,55,19]
        obs=dict(pos=np.array([0,0,.2]),quat=[1,0,0,0],opening=.08,images=[img,img])
        info,_=rgb.observe(obs)
        self.assertTrue(any(abs(r['u']-425)<30 for r in info['regions']))

    def test_wide_contour_has_no_center_grasp(self):
        d=frame(0)['data']
        d['regions'][0].update(center_span_exceeds_jaw=True,
            edge_hypotheses=[dict(u=455,v=500,height=34,yaw=0)],
            surface=dict(u=495,v=470,height=90,clearance=110))
        actions=compact.catalog(d)
        self.assertNotIn('grasp_1',actions)
        self.assertEqual(actions['release_1']['args']['u'],495)
        self.assertEqual(actions['edge1_1']['args']['u'],455)
