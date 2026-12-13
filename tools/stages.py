"""Drive assessment mode selection; referee topics are used only for evidence."""
import json,time,traceback,os
from pathlib import Path
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.parameter_client import AsyncParameterClient
from robomini_interfaces.msg import RuneState,ScoreBoard
from robomini_interfaces.srv import SetRuneMode

ROOT=Path(os.environ['ROBOMINI_ASSESSMENT_DIR'])
OUT=ROOT/'status.json'
rclpy.init();node=Node('assessment_runner')
params=AsyncParameterClient(node,'/robomini_aim')
service=node.create_client(SetRuneMode,'/rune/set_mode')
state=None;score=None;results=[]
def on_state(msg):
    global state
    state=dict(mode=msg.mode,round=int(msg.round),states=[int(x) for x in msg.target_states],
               stamp=msg.stamp.sec+msg.stamp.nanosec*1e-9)
def on_score(msg):
    global score
    score=dict(total=int(msg.total),mode_hits=[int(x) for x in msg.mode_hits],
               penalty=int(msg.penalty),balls_fired=int(msg.balls_fired))
node.create_subscription(RuneState,'/rune/state',on_state,20)
node.create_subscription(ScoreBoard,'/score',on_score,20)
def write(status,**extra):
    value=dict(status=status,state=state,score=score,completed=results,**extra)
    if status!='running' or 'baseline' in extra:print(json.dumps(value),flush=True)
    tmp=OUT.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(OUT)
def wait(future,seconds=15):
    rclpy.spin_until_future_complete(node,future,timeout_sec=seconds)
    if not future.done():raise RuntimeError('ROS service timeout')
    return future.result()
def set_param(name,value):
    result=wait(params.set_parameters([Parameter(name,value=value)]))
    if not result.results[0].successful:raise RuntimeError(result.results[0].reason)
try:
    start=time.monotonic();write('connecting')
    while time.monotonic()-start<120:
        rclpy.spin_once(node,timeout_sec=.1)
        if params.services_are_ready() and service.service_is_ready() and state and score:break
    else:
        raise RuntimeError('Services not discovered; nodes='+str(node.get_node_names_and_namespaces()))
    set_param('fire_enabled',False)
    all_modes=['fixed','random_fixed','small','big']
    selected=all_modes
    for mode in selected:
        idx=all_modes.index(mode)
        set_param('fire_enabled',False)
        request=SetRuneMode.Request();request.mode=mode;request.a=0.;request.omega=0.
        response=wait(service.call_async(request))
        if not response.success:raise RuntimeError('Mode switch failed: '+response.message)
        set_param('rune_mode',mode)
        state=None
        transition=time.monotonic()
        while time.monotonic()-transition<45:
            rclpy.spin_once(node,timeout_sec=.1)
            if state and state['mode']==mode and 2 not in state['states']:break
        else:raise RuntimeError('No clean mode start: '+mode)
        # Preserve a scoreboard baseline within each clean segment. The
        # referee publishes snapshots using simulation time, not wall time.
        begin_stamp=state['stamp']
        while state['stamp']-begin_stamp < .56:
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()-transition>120:
                raise RuntimeError('Simulation clock stalled: '+mode)
        baseline=score['mode_hits'][idx]
        write('running',mode=mode,baseline=baseline)
        set_param('fire_enabled',True)
        began=time.monotonic();last_write=0.
        while time.monotonic()-began<900:
            rclpy.spin_once(node,timeout_sec=.1)
            if time.monotonic()-last_write>=2:
                write('running',mode=mode,baseline=baseline,wall_elapsed_s=time.monotonic()-began)
                last_write=time.monotonic()
            if state and state['mode']==mode and state['states']==[2]*5 and score['mode_hits'][idx]-baseline>=5:
                results.append(dict(mode=mode,mode_hits_increment=score['mode_hits'][idx]-baseline,
                                    final_states=state['states'],wall_s=time.monotonic()-began,
                                    sim_time_s=state['stamp']))
                set_param('fire_enabled',False);write('stage_complete',mode=mode);break
            if state and state['mode']==mode and state['states'].count(2)==4 and 1 not in state['states']:
                raise RuntimeError('Upstream last-target timeout bug; preserving failed round evidence')
        else:raise RuntimeError('Mode timed out: '+mode)
    write('all_four_completed' if selected==all_modes else 'requested_modes_completed',
          native_gazebo=True,visual_pressure_world=os.environ['ROBOMINI_SCENE']=='complex',original_referee_and_target_models_preserved=True,requested_modes=selected)
except Exception as exc:
    try:set_param('fire_enabled',False)
    except Exception:pass
    write('failed',error=str(exc),traceback=traceback.format_exc(),nodes=node.get_node_names_and_namespaces())
    raise
finally:
    node.destroy_node()
    if rclpy.ok():rclpy.shutdown()
