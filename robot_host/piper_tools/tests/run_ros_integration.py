#!/usr/bin/python3
"""Run CLI against ROS mock nodes in domains different from the real arm's domain."""
import json
import os
from pathlib import Path
import signal
import subprocess
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
live_domain=int(os.environ.get('ROS_DOMAIN_ID','0'))
domains=iter([value for value in range(195,230) if value!=live_domain])
results=[]

def case(name,mode,commands,expected,checks=None):
    domain=next(domains)
    env=dict(os.environ,ROS_DOMAIN_ID=str(domain),ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',ROS_LOCALHOST_ONLY='1')
    with tempfile.TemporaryDirectory(prefix='piper-ros-mock-') as temp:
        directory=Path(temp)
        with (directory/'driver.log').open('w') as log:
            process=subprocess.Popen(['/usr/bin/python3',str(ROOT/'tests/ros_mock_driver.py'),'--mode',mode,'--directory',temp],env=env,stdout=log,stderr=log)
            try:
                deadline=time.monotonic()+5
                while not (directory/'ready').exists():
                    if process.poll() is not None or time.monotonic()>deadline:
                        raise RuntimeError((directory/'driver.log').read_text())
                    time.sleep(0.05)
                result=subprocess.run(['/usr/bin/python3',str(ROOT/'piper_cli.py'),*commands],env=env,capture_output=True,text=True,timeout=18)
                records=json.loads((directory/'received.json').read_text()) if (directory/'received.json').exists() else []
                assert result.returncode==expected,(name,result.returncode,result.stdout,result.stderr)
                if checks: checks(result,records)
                item={'name':name,'domain':domain,'exit_code':result.returncode,'published_to_mock':len(records),'stdout':result.stdout,'stderr':result.stderr}
                results.append(item)
                print('PASS:',name,'(mock domain',domain,', commands',len(records),')',flush=True)
            finally:
                process.send_signal(signal.SIGINT)
                try: process.wait(timeout=3)
                except subprocess.TimeoutExpired: process.kill();process.wait()

def no_commands(result,records):
    assert not records,records

def preview_gripper(result,records):
    no_commands(result,records)
    value=json.loads(result.stdout)
    assert value['target']=={'name':['gripper'],'position':[0.042],'effort':[1.0]},value

def one_jog(result,records):
    assert len(records)==1 and records[0]['name']==[f'joint{i}' for i in range(1,7)],records
    assert 'actual' in json.loads(result.stdout)

def one_gripper(result,records):
    assert len(records)==1 and records[0]=={'name':['gripper'],'position':[0.042],'effort':[1.0]},records

def one_command(result,records):
    assert len(records)==1,records

case('status with real DDS messages','reach',['status','--json'],0,no_commands)
case('jog preview publishes nothing','reach',['jog','--joint','joint4','--deg','1','--json'],0,no_commands)
case('gripper preview units and isolation','reach',['gripper','--mm','42','--json'],0,preview_gripper)
case('mock jog executes once and confirms feedback','reach',['jog','--joint','joint4','--deg','1','--execute','--json'],0,one_jog)
case('mock gripper executes once','reach',['gripper','--mm','42','--execute','--json'],0,one_gripper)
case('motion timeout does not resend','freeze',['jog','--joint','joint4','--deg','1','--execute','--timeout','1.5'],5,one_command)
case('feedback loss does not replay','drop',['jog','--joint','joint4','--deg','1','--execute'],3,one_command)
case('missing subscriber blocks publication','no_subscriber',['jog','--joint','joint4','--deg','1','--execute'],6,no_commands)
case('disabled motors block publication','disabled',['jog','--joint','joint4','--deg','1','--execute'],6,no_commands)
case('cached old feedback is rejected','stale',['status','--timeout','0.7'],3,no_commands)
(ROOT/'logs/ros_integration.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
print('All ROS integration tests passed. No CAN access; real ROS domain:',live_domain)
