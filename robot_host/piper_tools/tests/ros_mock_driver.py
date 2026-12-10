#!/usr/bin/python3
"""ROS-only fixture for an isolated test domain. No SDK/CAN imports or hardware."""
import argparse
import json
from pathlib import Path
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from diagnostic_msgs.msg import DiagnosticArray, DiagnosticStatus, KeyValue
from std_srvs.srv import SetBool

parser=argparse.ArgumentParser()
parser.add_argument('--mode',default='reach')
parser.add_argument('--directory',required=True)
args=parser.parse_args()
directory=Path(args.directory)
rclpy.init(args=[])
node=Node('agx_arm_ctrl_single_node')
for key,value in dict(arm_type='piper',effector_type='agx_gripper',can_port='can0',auto_enable=False,
                      speed_percent=10,control_enabled=True,fast_mode=False,fw_version='').items():
    node.declare_parameter(key,value)
names=[f'joint{i}' for i in range(1,7)]+['gripper']
positions=[0.2,0.4,-0.6,0.1,0.2,-0.3,0.03]
publishers={key:node.create_publisher(DiagnosticArray,f'/feedback/{key}_status',10) for key in ['arm','motor','gripper']}
feedback=node.create_publisher(JointState,'/feedback/joint_states',10)
received=[]
drop=False

def control(msg):
    global drop
    received.append({'name':list(msg.name),'position':list(msg.position),'effort':list(msg.effort)})
    (directory/'received.json').write_text(json.dumps(received))
    if args.mode=='drop': drop=True
    if args.mode=='reach':
        for name,value in zip(msg.name,msg.position): positions[names.index(name)]=value

if args.mode!='no_subscriber':
    node.create_subscription(JointState,'/control/move_j',control,1)
    node.create_subscription(JointState,'/control/joint_states',control,1)

def service(request,response):
    response.success=True
    response.message='Mock only; no hardware action'
    return response

node.create_service(SetBool,'/enable_agx_arm',service)
node.create_service(SetBool,'/control_enable',service)

def diagnostic(name,values):
    item=DiagnosticStatus();item.name=name;item.level=DiagnosticStatus.OK;item.message='mock'
    item.values=[KeyValue(key=k,value=v) for k,v in values.items()]
    return item

def publish():
    now=node.get_clock().now().to_msg()
    if not drop:
        msg=JointState();msg.header.stamp=now
        if args.mode=='stale': msg.header.stamp.sec-=10
        msg.name=names;msg.position=positions
        feedback.publish(msg)
    motor_faults=['undervoltage','motor_overtemp','driver_overcurrent','driver_overtemp','collision_tripped','driver_error','stall_tripped']
    gripper_faults=['voltage_too_low','motor_overheating','driver_overcurrent','driver_overheating','sensor_status','driver_error_status']
    entries={
        'arm':[diagnostic('arm',{'arm_status':'0','err_status':'0','ctrl_mode':'1','teach_status':'0'})],
        'motor':[diagnostic(name,{'enabled':'false' if args.mode=='disabled' else 'true',**{key:'false' for key in motor_faults}}) for name in names[:6]],
        'gripper':[diagnostic('gripper',{'driver_enable_status':'true',**{key:'false' for key in gripper_faults}})],
    }
    for key,items in entries.items():
        msg=DiagnosticArray();msg.header.stamp=now;msg.status=items
        publishers[key].publish(msg)

node.create_timer(0.02,publish)
(directory/'ready').write_text('ROS mock only; no CAN\n')
try:
    rclpy.spin(node)
except KeyboardInterrupt:
    pass
finally:
    node.destroy_node()
    rclpy.try_shutdown()
