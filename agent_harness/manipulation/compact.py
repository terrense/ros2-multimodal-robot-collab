"""Constrained choice interface for small local vision-language models.

IDs name one measurable target in THIS frame, not classes or workflow steps.
No simulator, key, task-name branch or language-specific object heuristic.
"""
import json
from . import protocol


def catalog(data):
    actions = {}
    for region in data["regions"]:
        i = str(region["id"])
        x = dict(u=region["u"],v=region["v"],height=max(21,region["z_hint_mm"]))
        for k,p in enumerate(region.get("edge_hypotheses",[])):
            actions["edge"+str(k+1)+"_"+i]=dict(skill="grasp",args=p)
        if not region.get("center_span_exceeds_jaw"):
            actions["grasp_"+i]=dict(skill="grasp",args=dict(**x,yaw=0))
        dest=region.get("surface") or dict(**x,clearance=95)
        actions["release_"+i]=dict(skill="release",args=dest)
    for i,k in enumerate("xyz"):
        for sign in (-1,1):
            v=[0]*3
            v[i]=sign*60
            actions["move_"+k+("+" if sign>0 else "-")]=dict(skill="move",args=dict(zip("xyz",v,strict=True)))
    for k in ("open","close"):
        actions[k]=dict(skill=k,args={})
    actions["wait"]=dict(skill="wait",args=dict(steps=5))
    unique = {}
    for name, command in actions.items():
        protocol.interpret(json.dumps(command))
        if command not in unique.values():
            unique[name] = command
    return unique


def compact(stage,request):
    data=request["view"]["data"]
    choices=catalog(data)
    context=dict(goal=data["instruction"],xyz=data["xyz_mm"],gap=data["opening_mm"],
                 possibly_carrying=data["carried"],budget=data["remaining"],
                 previous=request["history"],execution=data.get("execution"))
    context["visual_hints"]=[dict(id=r["id"],xy=[r["u"],r["v"]],shape=r["kind"],
        width=r["width_mm"],possible_surface=bool(r.get("surface"))) for r in data["regions"]]
    common=("You operate a robot. Select one action based on visible evidence. "
            "Images are the workspace, wrist and enlarged crops. Numbers identify regions in the current image only. "
            "grasp_N picks up region N. edge1_N and edge2_N pinch opposite edges of wide items. "
            "release_N transports and drops at region N. open and close change the jaw in place. "
            "move changes one axis by 60 mm. +x is down the image, +y left, +z upwards. "
            "Gap ~78 means open, ~0 means empty closure. A completed motion need not accomplish the goal. "
            "Use the new images to check the effect. Return only a JSON object.")
    if "memory" in request:
        bank=request["memory"]
        context["evidence"]=dict(last=bank["evidence"][-1:],streak=bank.get("consecutive",0),
                                 recalled=bank["recalled"],failures=[f["suspect"] for f in bank["failures"]])
    if stage=="selection":
        branches=request["comparison"]["branches"]
        names=[next(k for k,v in choices.items() if v==t["action"]) for t in branches]
        context["alternatives"]=[dict(name=n,score=t["score"],effect=t["outcome"],
             cost=t["duration_steps"],delta=t["delta_mm"]) for n,t in zip(names,branches,strict=True)]
        # Restrict only the local RUA selector. Proposals remain visible in
        # the trace. No task semantics and no action outside the model's list.
        viable=[n for n,t in zip(names,branches,strict=True) if t["score"]>=0]
        if viable:
            names=viable
        context["eligible"]=names
        common+=" Compare alternatives. Scores estimate geometry, not semantics. Choose the action with strongest evidence."
    else:
        names=list(choices)
        context["available"]=names
    keys=["first","second"] if stage=="proposal" else ["first"]
    if stage=="proposal":
        common+=" Propose two DISTINCT alternatives for the same instant. Do not describe a sequence."
    common+=" Use fields "+", ".join(keys)+" with exact action names."
    schema=dict(type="object",additionalProperties=False,required=keys,
              properties={key:dict(type="string",enum=names) for key in keys})
    if stage == "proposal":
        # Mask the first answer from the second field. Both are still generated
        # by the model. The broker never contributes a fallback proposal.
        schema = {"oneOf": [
            dict(type="object", additionalProperties=False, required=keys,
                 properties=dict(first=dict(type="string", enum=[first]),
                                 second=dict(type="string", enum=[k for k in names
                                                          if choices[k] != choices[first]])))
            for first in names
        ]}
    return common,context,schema


def expand(stage,request,reply):
    obj=protocol.parse(reply)
    actions=catalog(request["view"]["data"])
    keys=["first","second"] if stage=="proposal" else ["first"]
    if not isinstance(obj,dict) or set(obj)!=set(keys): raise ValueError("invalid choice structure")
    if not all(isinstance(obj[k],str) and obj[k] in actions for k in keys):
        raise ValueError("unknown choice")
    if len(set(obj.values()))!=len(keys):raise ValueError("duplicate choice")
    chosen=[actions[obj[k]] for k in keys]
    if stage=="proposal":
        if chosen[0] == chosen[1]:raise ValueError("indistinguishable commands")
        answer=dict(options=chosen)
    elif stage=="selection":
        if obj["first"] not in compact(stage,request)[1]["eligible"]:
            raise ValueError("ineligible option")
        answer=dict(selected=request["proposed"].index(chosen[0]),reason=obj["first"])
    elif stage=="direct":answer=chosen[0]
    else:raise ValueError("unrecognized stage")
    return json.dumps(answer,ensure_ascii=False)
