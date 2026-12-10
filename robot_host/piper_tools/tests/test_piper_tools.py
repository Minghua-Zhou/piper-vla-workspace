"""Offline tests: real ROS message objects, fake clocks/transport, no ROS graph or CAN."""
import contextlib
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from piper_core import (
    Diagnostic, FeedbackStore, GRIPPER_FAULTS, JOINTS, MOTOR_FAULTS,
    ToolError, execute_once, health_issues, load_profile, make_plan,
    parameter_issues, validate_request,
)
from piper_cli import RosTransport, main, status_data
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from sensor_msgs.msg import JointState

PROFILE = load_profile(ROOT / 'piper_model.json')
POSE = dict(zip((*JOINTS, 'gripper'), (0.2, 0.4, -0.6, 0.1, 0.2, -0.3, 0.03)))
EPOCH = 1_700_000_000_000_000_000


def fill_health(store, now=0.0, *, enabled=True, gripper_enabled=True):
    stamp = EPOCH + int(now * 1e9)
    def diag(name, values):
        return Diagnostic(name, 0, 'OK', values, stamp, now)
    store.diagnostics = {
        'arm': {'arm': diag('arm', {'ctrl_mode':'1', 'arm_status':'0', 'teach_status':'0', 'err_status':'0'})},
        'motor': {name: diag(name, {'enabled': str(enabled).lower(), **{key:'false' for key in MOTOR_FAULTS}}) for name in JOINTS},
        'gripper': {'gripper': diag('gripper', {'driver_enable_status':str(gripper_enabled).lower(), **{key:'false' for key in GRIPPER_FAULTS}})},
    }


def store_at(now=0.0, pose=None):
    store = FeedbackStore()
    pose = pose or POSE
    store.accept_joint(list(pose), list(pose.values()), EPOCH + int(now*1e9), now)
    fill_health(store, now)
    return store


class FakeTransport:
    def __init__(self, mode='reach'):
        self.now = 0.0
        self.store = store_at()
        self.sent = []
        self.mode = mode

    def monotonic(self):
        return self.now

    def feedback(self):
        return self.store.fresh_joint(self.now, EPOCH + int(self.now*1e9))

    def check_health(self, kind):
        issues = health_issues(self.store, kind, self.now, EPOCH+int(self.now*1e9))
        if issues:
            raise ToolError('; '.join(issues), 6)

    def check_execution(self, plan):
        self.check_health(plan.kind)

    def publish_once(self, plan):
        self.sent.append(plan)

    def spin(self, seconds):
        self.now += seconds
        if self.mode == 'feedback_loss':
            return
        pose = dict(POSE)
        if self.mode == 'reach':
            pose.update(zip(self.sent[0].names, self.sent[0].positions))
        self.store.accept_joint(list(pose), list(pose.values()), EPOCH+int(self.now*1e9), self.now)
        fill_health(self.store, self.now)
        if self.mode == 'fault':
            self.store.diagnostics['motor']['joint3'].values['driver_error'] = 'true'


class ValidationTests(unittest.TestCase):
    def test_named_jog_preserves_all_other_axes_even_if_feedback_is_shuffled(self):
        names = ['gripper', 'joint6', 'joint2', 'joint5', 'joint3', 'joint1', 'joint4']
        store = FeedbackStore()
        store.accept_joint(names, [POSE[n] for n in names], EPOCH, 0)
        plan = make_plan('jog', store.joint, PROFILE, joint='joint4', deg=-1.0)
        self.assertEqual(plan.names, JOINTS)
        self.assertNotIn('gripper', plan.names)
        for name, target in zip(plan.names, plan.positions):
            self.assertAlmostEqual(target, POSE[name] + (math.radians(-1) if name == 'joint4' else 0))

    def test_bad_steps_and_nonfinite_values(self):
        for deg in (0, 2.00001, -2.00001, float('nan'), float('inf')):
            with self.subTest(deg=deg), self.assertRaises(ToolError):
                validate_request('jog', PROFILE, joint='joint1', deg=deg)
        for deg in (-2, 2):
            validate_request('jog', PROFILE, joint='joint1', deg=deg)

    def test_limit_violation_is_rejected_without_clamping(self):
        pose = dict(POSE, joint1=PROFILE['joint_limits_rad']['joint1'][1])
        with self.assertRaisesRegex(ToolError, '超出本机限位'):
            make_plan('jog', store_at(pose=pose).joint, PROFILE, joint='joint1', deg=0.5)

    def test_unmodified_axis_outside_limit_is_not_zero_filled(self):
        with self.assertRaisesRegex(ToolError, 'joint3'):
            make_plan('jog', store_at(pose=dict(POSE, joint3=0.1)).joint, PROFILE, joint='joint1', deg=0.5)

    def test_gripper_contains_only_gripper_and_uses_meters_and_newtons(self):
        plan = make_plan('gripper', store_at().joint, PROFILE, mm=42.0, force=1.0)
        self.assertEqual(plan.names, ('gripper',))
        self.assertAlmostEqual(plan.positions[0], 0.042)
        self.assertEqual(plan.effort, (1.0,))

    def test_gripper_range_force_and_nonfinite(self):
        for mm, force in ((-1,1), (101,1), (30,0), (30,3.1), (float('nan'),1), (30,float('inf'))):
            with self.subTest(mm=mm, force=force), self.assertRaises(ToolError):
                make_plan('gripper', store_at().joint, PROFILE, mm=mm, force=force)
        for mm, force in ((0,0.5),(100,3)):
            make_plan('gripper', store_at().joint, PROFILE, mm=mm, force=force)

    def test_malformed_feedback_invalidates_old_sample(self):
        for names, positions in ((['joint1']*6,[0]*6), (list(JOINTS),[0]*5),
                                 (list(JOINTS),[float('nan')]*6)):
            store = store_at()
            store.accept_joint(names,positions,EPOCH+100,0.1)
            with self.assertRaises(ToolError):
                store.fresh_joint(0.1,EPOCH+100_000_000)

    def test_cached_message_does_not_refresh_freshness(self):
        store = store_at()
        store.accept_joint(list(POSE),list(POSE.values()),EPOCH,0.7)
        with self.assertRaises(ToolError):
            store.fresh_joint(0.7,EPOCH+700_000_000)

    def test_old_source_stamp_rejected_even_if_just_received(self):
        store = store_at()
        with self.assertRaises(ToolError):
            store.fresh_joint(0.0,EPOCH+2_000_000_000)

    def test_disabled_unknown_and_stale_diagnostics_block_execution(self):
        for change in ('disabled','unknown','stale','fault','teaching'):
            store=store_at()
            if change=='disabled': fill_health(store,enabled=False)
            if change=='unknown': store.diagnostics['motor']['joint1'].values['enabled']='unknown'
            if change=='stale': store.diagnostics['motor']['joint1']=Diagnostic('joint1',3,'stale',{},EPOCH,0)
            if change=='fault': store.diagnostics['motor']['joint1'].values['stall_tripped']='true'
            if change=='teaching': store.diagnostics['arm']['arm'].values['arm_status']='11'
            with self.subTest(change=change): self.assertTrue(health_issues(store,'jog',0,EPOCH))

    def test_gripper_must_already_be_enabled(self):
        store=store_at(); fill_health(store,gripper_enabled=False)
        self.assertFalse(health_issues(store,'jog',0,EPOCH))
        self.assertTrue(health_issues(store,'gripper',0,EPOCH))

    def test_wrong_model_and_invalid_speed_block(self):
        params=dict(arm_type='piper',effector_type='agx_gripper',can_port='can0',auto_enable=False,speed_percent=10,use_sim_time=False)
        self.assertFalse(parameter_issues(params,PROFILE))
        self.assertTrue(parameter_issues(dict(params,arm_type='piper_x'),PROFILE))
        self.assertFalse(parameter_issues(dict(params,speed_percent=100),PROFILE))
        self.assertTrue(parameter_issues(dict(params,speed_percent=101),PROFILE))


class MotionTests(unittest.TestCase):
    def plan(self, kind='jog', deg=1):
        return make_plan(kind,store_at().joint,PROFILE,joint='joint1',deg=deg,mm=40,force=1)

    def test_success_publishes_exactly_once_and_requires_settled_new_feedback(self):
        transport=FakeTransport()
        result=execute_once(transport,self.plan(),1)
        self.assertEqual(len(transport.sent),1)
        self.assertGreaterEqual(transport.now,0.25)
        self.assertAlmostEqual(result.positions['joint1'],POSE['joint1']+math.radians(1))

    def test_gripper_success_only_changes_gripper(self):
        transport=FakeTransport()
        result=execute_once(transport,self.plan('gripper'),1)
        self.assertEqual(len(transport.sent),1)
        self.assertAlmostEqual(result.positions['gripper'],0.04)
        for name in JOINTS: self.assertEqual(result.positions[name],POSE[name])

    def test_timeout_does_not_retry(self):
        transport=FakeTransport('no_reach')
        with self.assertRaises(ToolError) as caught: execute_once(transport,self.plan(),0.8)
        self.assertEqual(caught.exception.code,5)
        self.assertEqual(len(transport.sent),1)

    def test_tiny_step_does_not_succeed_at_starting_position(self):
        transport=FakeTransport('no_reach')
        with self.assertRaises(ToolError): execute_once(transport,self.plan(deg=0.01),0.8)
        self.assertEqual(len(transport.sent),1)

    def test_feedback_loss_exits_and_never_replays(self):
        transport=FakeTransport('feedback_loss')
        with self.assertRaises(ToolError) as caught: execute_once(transport,self.plan(),2)
        self.assertEqual(caught.exception.code,3)
        self.assertLess(transport.now,0.7)
        self.assertEqual(len(transport.sent),1)

    def test_fault_after_send_does_not_retry(self):
        transport=FakeTransport('fault')
        with self.assertRaises(ToolError) as caught: execute_once(transport,self.plan(),2)
        self.assertEqual(caught.exception.code,6)
        self.assertEqual(len(transport.sent),1)

    def test_disabled_preflight_publishes_nothing(self):
        transport=FakeTransport(); fill_health(transport.store,enabled=False)
        with self.assertRaises(ToolError): execute_once(transport,self.plan(),1)
        self.assertEqual(transport.sent,[])


class RealMessageTests(unittest.TestCase):
    def test_jazzy_byte_level_is_normalized_and_json_serializable(self):
        transport=RosTransport.__new__(RosTransport); transport.store=FeedbackStore()
        msg=DiagnosticArray(); msg.header.stamp.sec=1_700_000_000
        item=DiagnosticStatus(); item.name='arm'; item.level=DiagnosticStatus.OK
        item.values=[KeyValue(key='arm_status',value='0')]; msg.status=[item]
        transport._diagnostic('arm',msg)
        value=transport.store.diagnostics['arm']['arm']
        self.assertEqual(value.level,0)
        self.assertIs(type(value.level),int)
        json.dumps({'level':value.level,'values':dict(value.values)},allow_nan=False)

    def test_real_jointstate_message_fields_and_one_publication(self):
        for kind in ('jog','gripper'):
            transport=RosTransport.__new__(RosTransport)
            messages=[]
            transport.JointState=JointState; transport.published=False
            transport.publisher=SimpleNamespace(publish=messages.append)
            stamp=JointState().header.stamp
            transport.node=SimpleNamespace(get_clock=lambda:SimpleNamespace(now=lambda:SimpleNamespace(to_msg=lambda:stamp)))
            plan=make_plan(kind,store_at().joint,PROFILE,joint='joint2',deg=1,mm=50,force=1)
            transport.publish_once(plan)
            self.assertEqual(list(messages[0].name),list(JOINTS) if kind=='jog' else ['gripper'])
            self.assertEqual(list(messages[0].position),list(plan.positions))
            with self.assertRaises(ToolError): transport.publish_once(plan)
            self.assertEqual(len(messages),1)

    def test_bad_cli_arguments_exit_before_ros_initialization(self):
        for args in [['jog','--joint','joint1','--deg','3'],['jog','--joint','joint1','--deg','nan'],
                     ['gripper','--mm','-1'],['gripper','--mm','30','--force','4']]:
            result=subprocess.run(['/usr/bin/python3',str(ROOT/'piper_cli.py'),*args],capture_output=True,text=True)
            self.assertEqual(result.returncode,2,result.stderr)
            self.assertNotIn('TRANSPORT_UDP',result.stdout+result.stderr)


if __name__=='__main__':
    unittest.main()
