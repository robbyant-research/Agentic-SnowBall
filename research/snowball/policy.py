"""Perception, memory and operator dispatch; motion arguments pass through unchanged."""
import copy,json
from dataclasses import replace
from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import MotionOutcome
from .experience import witness_attribution
from .knowledge import function
from .motion_core import MotionCore


class EefAgentPolicy(MotionCore):
    def __init__(self, *args, preview_renderer=None, **kwargs):
        self.preview_renderer=preview_renderer
        super().__init__(*args, **kwargs)

    def act(self, observation):
        if self.research is not None:
            self.research.automatic_repeat_sink=getattr(self._client,'set_automatic_repeat',None)
        return super().act(observation)

    def _validate_depth_mode(self):
        if self.research is not None and not self.research.perception.depth:
            from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.policy import validate_rgb_only_depth
            return validate_rgb_only_depth(self._env)
        return super()._validate_depth_mode()

    def _state_block(self, observation):
        """Keep measured state and acknowledged commands distinct in every input."""
        from XPolicyLab.policy.GPT_6_Astra_Direct_EEF import pose
        from XPolicyLab.policy.GPT_6_Astra_Direct_EEF.inspect.trace import named_state
        measured={arm:self._measured_values(observation,arm) for arm in pose.ARMS}
        lines=[f"Instruction: {observation.instruction or ''}",
            "World-frame grasp-point poses (metres; degrees from the straight-down reference). "
            "Gripper readings are normalized robot telemetry, separate from confirmed commands; neither proves holding:"]
        import math
        def format_reading(value):
            try:raw=float(value[0])
            except (TypeError,ValueError,IndexError):return 'unavailable'
            return f'{raw:.3f}' if math.isfinite(raw) else 'unavailable'
        confirmed=self._last_executed_action
        for label in pose.labels():
            arm,_,axis=label.partition('_')
            if axis=='gripper':
                raw=observation.state.get(f'{arm}_ee_joint_state')
                reading=format_reading(raw)
                value=confirmed.get(f'{arm}_ee_joint_state') if confirmed is not None else None
                command=format_reading(value)
                lines.append(f'{label}={reading} (normalized state reading); last_confirmed_command={command}')
            elif measured[arm] is None:lines.append(f'{label}=unavailable')
            elif axis in pose.ANGLE_AXES:lines.append(f'{label}={measured[arm][axis]:.1f}')
            else:lines.append(f'{label}={measured[arm][axis]:.4f}')
        joints=named_state(self.action_spec.labels,observation.state)
        for arm in pose.ARMS:joints.pop(f'{arm}_gripper',None)
        lines.append('Arm joint angles, radians, for context; not commandable:')
        lines.extend(f'{label}={value:.4f}' for label,value in joints.items())
        return '\n'.join(lines)

    def _build_tools(self, action_spec):
        tools=[tool for tool in super()._build_tools(action_spec)
               if tool['function']['name']!='give_up']
        if self.research is not None:
            tools=[t for t in tools if t['function']['name'] not in self.research.perception.forbidden_tools]
        for tool in tools:
            if tool['function']['name']=='inspect_surface':
                from .surface import plane_fit_parameter

                tool['function']['parameters']['properties']['fit_local_planes'] = plane_fit_parameter()
                tool['function']['description'] += (
                    ' When inferring a particular face orientation from several samples, first check in RGB that they lie on that same functional face; '
                    'points on different faces or a small fit residual do not establish its normal.')
        move=next(t['function'] for t in tools if t['function']['name']=='move_eef')
        original=('pitch_deg turns about world +x (0 is straight down, '
            '+90 is horizontal pointing at world +y), roll_deg about world '
            '+y, and yaw_deg about world +z, which is the jaw rotation of a '
            'straight-down grasp.')
        if move['description'].count(original)!=1:
            raise ValueError('Inherited move_eef angle description changed; verify its composition before use')
        move['description']=move['description'].replace(original,
            'These are absolute Euler parameters composed as '
            'Rz(yaw_deg) Ry(roll_deg) Rx(pitch_deg) Rref, applied right to left; '
            'Rref is the fixed straight-down reference. They are not independent '
            'world-axis increments. With the other parameters fixed, changing '
            'roll turns about Rz(yaw) applied to world +y; changing pitch turns '
            'about Rz(yaw) Ry(roll) applied to world +x; changing yaw turns about '
            'world +z. At roll=yaw=0, pitch=+90 points the tool at world +y.')
        move['parameters']['properties'].update({
            'preview':{'type':'boolean','description':'Return validated plan cost without executing it. No future command is latched.'},
            'execute_max_s':{'type':'number','exclusiveMinimum':0,'description':'Execute only this initial duration, observe, then replan from measured state. No automatic continuation.'},
            'max_duration_s':{'type':'number','exclusiveMinimum':0,'description':'Reject the full plan if longer; no actions are executed.'},
            'max_joint_travel_deg':{'type':'number','exclusiveMinimum':0,'description':'Reject if any single joint cumulative path travel exceeds this. End-effector angle alone can hide a long joint path.'}})
        if self.research is not None:
            from .rgb_views import feedback_schema,tool as rgb_tool
            from .harness_tools import plan_tools,experience_schema
            move['parameters']['properties'].update(feedback=feedback_schema(),**experience_schema())
            planning_tools=plan_tools(move['parameters']['properties']['targets'],self.research.tool_properties())
            planning_tools[0]['function']['parameters']['properties']['preview_camera']={
                'type':'string','minLength':1,'maxLength':80,
                'description':'Optional one-camera overlay of the compiled grasp path in the fixed current source RGB. '
                    'Requires camera calibration. Omit for numeric-only preview.'}
            tools.extend(planning_tools)
            tools.append(rgb_tool())
            from .wrist_guidance import tool as grasp_tool
            tools.append(grasp_tool(rgb_probes=not self.research.perception.calibrated_camera))
            if self.research.perception.relative_depth_order:
                from .vision.depth_tool import tool as depth_tool

                tools.append(depth_tool())
            camera = getattr(self.research, 'screen_direction_camera', None)
            if camera is not None:
                from .vision.screen_direction_tool import tool as direction_tool

                tools.append(direction_tool(camera))
        tools.append(function('hold','Advance simulation by continuing the last confirmed joint/jaw commands, then observe. '
            'Also bounded by the configured continuous execution cap. This does not guarantee physical stillness or retention; use a short duration at uncertain contact.',
            {'seconds':{'type':'number','exclusiveMinimum':0,'maximum':5},'note':{'type':'string'}},['seconds']))
        if getattr(self.research,'decision_learning',False):
            from .decision_learning import use_schema
            for tool in tools:
                definition=tool['function']
                if definition['name']=='query_experience':
                    definition['parameters']['properties']['level']['enum'].append('decision_question')
                if definition['name'] in ('move_eef','execute_plan','hold'):
                    definition['parameters']['properties']['decision_question_use']=use_schema(for_hold=definition['name']=='hold')
        from .clarification import tool
        tools.append(tool())
        from .witness import tool as witness_tool
        tools.append(witness_tool())
        if getattr(self.research, 'source_archive', None) is not None:
            from .experience.witness_access import tool as archive_tool

            tools.append(archive_tool())
        views = witness_attribution.available_views(self.research)
        if views:
            for item in tools:
                definition = item['function']
                if definition['name'] in witness_attribution.TOOLS:
                    definition['parameters']['properties'][witness_attribution.BASIS] = (
                        witness_attribution.basis_schema(views)
                    )
        from .knowledge import outline_schema
        tools.append(function('finish_task',
            'Declare completion only when the current public evidence supports every required task condition, '
            'including any required home return. Continue while a required condition remains unresolved. Stop robot '
            'actions. This is your fallible claim, not a simulator verdict. The host alone owns the experiment queue. '
            'Record material uncertainty. Also decide whether this episode showed a relation across actions that could '
            'inform later choices of how far to act between observations or where an observation was needed. If so, include'
            ' a compact episode_outline in this call with the fewest spans needed; do not restate routine steps that '
            'carried no condition or feedback that mattered. Bound spans only with receipt IDs (previous_execution.id '
            'values) from this episode that you can identify exactly. Keep material entry conditions, feedback that '
            'continued or changed an action, failures, recoveries and unknowns. A successful sequence does not show that an'
            ' intermediate observation was unnecessary. Otherwise pass episode_outline: [] and give the reason in one short'
            ' clause of uncertainty. Never add calls, guess IDs or pad spans to fill it; an outline that fails validation '
            'is discarded. It is unreviewed navigation, not an execution script or a success certificate.',
            {'observation_id':{'type':'string'},'conclusion':{'type':'string'},
             'all_required_conditions_supported':{'type':'boolean'},
             'uncertainty':{'type':'string'},'episode_outline':outline_schema()},
            ['observation_id','conclusion','all_required_conditions_supported','uncertainty']))
        if self.research is not None:
            for entry in tools:
                fn=entry['function']
                if fn['name'] in ('move_eef','execute_plan','inspect_surface'):
                    fn['parameters']['properties']['next_experience_question']={
                        'type':'string','minLength':1,'maxLength':500,
                        'description':'Optional specific question needed for the next decision after this action/measurement. '
                            'At a phase change (including returning home), changed conditions, or uncertain recovery, '
                            'name the decision and relevant public conditions. The host retrieves one qualified historical '
                            'statement without another model call and returns it with the next observation. '
                            'A rank or historical statement is not proof of current applicability. Omit when no information is needed.'}
        return tools

    def _observation_message(self, observation):
        # Neither the inherited SDK readout nor motion planning may see H.
        observation=replace(observation,remaining_steps=None,
            extra={k:v for k,v in observation.extra.items() if k!='env_step'})
        message=super()._observation_message(observation)
        for part in message['content']:
            if part.get('type')=='text' and part.get('text','').startswith('RGB_REFERENCE '):
                reference=json.loads(part['text'].removeprefix('RGB_REFERENCE '))
                reference.pop('env_step',None)
                if self.research is not None:
                    source=self.research.current_observation
                    image=source['data'].get('images',{}).get(reference.get('camera')) if source and source['id']==reference.get('observation_id') else None
                    if image:reference.update(sha256=image['sha256'],source_RGB_sha256=image['sha256'],view_kind='full')
                part['text']='RGB_REFERENCE '+json.dumps({**reference,'temporal_role':'new_observation'})
        selection=getattr(self,'_next_feedback',None)
        self._next_feedback=None
        if selection is not None and self.research is not None:
            from .rgb_views import natural,validate_feedback
            last=self.research.last_receipt
            try:
                selection=validate_feedback(selection,observation)
                tracking=last['data'].get('tracking',{}) if last else {}
                if last and (last['data'].get('execution')!='complete' or not isinstance(tracking,dict) or tracking.get('status') in ('interrupted','unreached','unknown')):raise ValueError('Partial, unknown or failed tracking requires full RGB')
                message=natural(self,observation,message,selection)
            except ValueError as error:
                self.research.trace.event('rgb_feedback_fallback',{'source_observation':observation.extra['evidence_id'],
                    'reason':str(error),'selection':'all_full_images'})
                message['content'][0]['text']+='\nFeedback selection unavailable or full RGB required by execution feedback; all full RGB views returned.'
        if self.research is not None:
            from .plans import _identity
            self._pending_observation_delivery={'observation_id':observation.extra['evidence_id'],
                'physical_identity':_identity(self,self.research,observation)['physical_identity'],
                'views':[json.loads(p['text'].removeprefix('RGB_REFERENCE ')) for p in message['content']
                    if p.get('type')=='text' and p.get('text','').startswith('RGB_REFERENCE ')]}
        return message

    def _record_turn(self,response,**kwargs):
        result=super()._record_turn(response,**kwargs)
        if self.research is not None:
            if witness_attribution.available_views(self.research):
                self.research.archive_attempt = getattr(self._client, 'last_attempt_id', None)
            self.research.note_automatic_delivery(policy_call_index=self.calls,
                native_attempt_id=getattr(self._client,'last_attempt_id',None),
                delivery=getattr(self._client,'last_delivery',None))
            if getattr(self.research,'decision_learning',False):
                from .decision_learning import note_delivery
                note_delivery(self.research,getattr(self._client,'last_delivery',None),self.calls)
        if self.research is not None and self._pending_observation_delivery is not None:
            from .plans import note_delivery
            transport=getattr(self._client,'last_delivery',None)
            if transport is not None:
                new_views=transport['views'];attempt=transport['native_attempt_id'];manifest=transport['manifest_sha256']
                provenance='successful_native_transport_manifest'
            else:
                from .media import supplied_views
                new_views=supplied_views(self._messages[self._visual_submitted_messages:])
                attempt=None;manifest=None;provenance='successful_client_host_message_delta'
            self._visual_submitted_messages=len(self._messages)
            pending=self._pending_observation_delivery
            scope=self._visual_delivery_scope
            if scope is None or any(scope[k]!=pending[k] for k in ('observation_id','physical_identity')):
                scope={k:copy.deepcopy(pending[k]) for k in ('observation_id','physical_identity')}
                scope.update(views=[],historical_views=[],first_current_view_delivery=None)
            delivered_in={'native_attempt_id':attempt,'policy_call_index':self.calls,'manifest_sha256':manifest}
            def key(view):return json.dumps({k:view.get(k) for k in ('observation_id','camera','sha256','view_kind','roi_xyxy','resolution_wh')},sort_keys=True)
            for view in new_views:
                current=(view.get('observation_id')==scope['observation_id'] and
                    view.get('temporal_role') in ('new_observation','local_rgb_evidence'))
                container=scope['views'] if current else scope['historical_views']
                if not any(key(old)==key(view) for old in container):container.append({**copy.deepcopy(view),'delivered_in':delivered_in})
                if current and scope['first_current_view_delivery'] is None:scope['first_current_view_delivery']=delivered_in
            self._visual_delivery_scope=scope
            delivery={**copy.deepcopy(scope),'policy_call_index':self.calls,'delivered':bool(scope['views']),
                'approval_native_attempt_id':attempt,'latest_manifest_sha256':manifest,'provenance':provenance,
                'qualification':'Distinct views delivered in this observation context; repeats omitted. Delivery does not prove current native retention, interpretation or correctness.'}
            note_delivery(self,delivery)
            if new_views:self.research.trace.event('observation_delivery',{
                'observation_id':scope['observation_id'],'new_views':new_views,'delivered_in':delivered_in,'provenance':provenance})
        return result

    def _decision_question_use(self, item, *, tool, rejected_plan=None):
        if item is None:
            return None
        from .decision_learning import mark_use
        try:
            return mark_use(self.research,item,tool=tool,rejected_plan=rejected_plan)
        except ValueError as error:
            self.research.trace.event('decision_question_use_unverified', {
                'observation':self.research.current_observation['id'],'reason':str(error)})
            return None

    def _is_motion_tool(self,name):
        # Catch a stale stop response before the inherited SDK stop branch.
        return name in ('plan_motion','execute_plan','inspect_rgb','measure_grasp_offset','compare_relative_depth','predict_screen_direction','move_eef_stages','finish_task','give_up','hold','query_body_history','request_task_clarification','view_case_witness','view_observed_interval') or super()._is_motion_tool(name)

    def _handle_motion(self,name,arguments,observation):
        witness_enabled = bool(witness_attribution.available_views(self.research))
        basis_key = witness_attribution.BASIS
        previous_plan = getattr(self, '_compiled_plan', None)
        declares_witness = witness_enabled and name in witness_attribution.TOOLS and basis_key in arguments
        command = (
            {key: value for key, value in arguments.items() if key != basis_key}
            if declares_witness else arguments
        )
        outcome = self._dispatch_motion(name,command,observation)
        if witness_enabled and name == 'execute_plan' and outcome.chunk is not None:
            # An approval declaration is local to one executed window.
            outcome.chunk.plan.pop(basis_key, None)
        if declares_witness:
            proposal = getattr(self, '_compiled_plan', None) if name == 'plan_motion' else None
            if proposal is previous_plan:
                proposal = None
            plan = outcome.chunk.plan if name == 'execute_plan' and outcome.chunk is not None else proposal
            if outcome.chunk is not None or proposal is not None:
                link = witness_attribution.record_attribution(
                    self.research, arguments[basis_key], name, self.research.archive_attempt,
                    getattr(self._client, 'last_delivery', None), plan_id=plan['id'] if plan else None,
                )
                if link is not None:
                    if proposal is not None:
                        proposal[witness_attribution.PROPOSAL_BASIS] = link
                    elif plan is not None:
                        plan[basis_key] = link
                    else:
                        chunk = outcome.chunk
                        strategy = {**chunk.meta.get('execution_strategy', {}), basis_key: link}
                        outcome = replace(outcome, chunk=replace(
                            chunk, meta={**chunk.meta, 'execution_strategy': strategy},
                        ))
        timing = getattr(self.research, 'witness_timing', None)
        if timing is not None:
            timing.note_motion(name, arguments, self.research.archive_attempt,
                               observation.extra['evidence_id'], outcome.chunk is not None)
        # Validated no-motion feedback can be used to recover within the primary ledger.
        if outcome.repairable and outcome.chunk is None and self.research is not None and self.research.budget is not None:
            return replace(outcome, repairable=False)
        return outcome

    def _dispatch_motion(self,name,arguments,observation):
        if name=='give_up':
            return MotionOutcome(chunk=None,repairable=False,tool_result=json.dumps({
                'status':'early_stop_rejected','robot_actions':0,
                'guidance':'Identify the unresolved public goal and the failed prerequisite. Use current observations to choose an informative recovery test or an independent reachable subgoal.'}))
        question=None
        decision_use=None
        if (name in ('move_eef','execute_plan','hold') and self.research is not None
                and getattr(self.research,'decision_learning',False) and 'decision_question_use' in arguments):
            decision_use=arguments['decision_question_use']
            arguments={k:v for k,v in arguments.items() if k!='decision_question_use'}
        if name in ('move_eef','execute_plan','inspect_surface') and 'next_experience_question' in arguments:
            question=arguments['next_experience_question']
            if not isinstance(question,str) or not 0<len(question.strip())<=500:
                return self._repair('next_experience_question must be a nonempty question of at most500 characters')
            arguments={k:v for k,v in arguments.items() if k!='next_experience_question'}
        if name in ('plan_motion','execute_plan','inspect_rgb','measure_grasp_offset','compare_relative_depth','predict_screen_direction'):
            if self.research is None:return self._repair('Research harness required')
            try:
                if name in ('compare_relative_depth', 'predict_screen_direction'):
                    current = self.research.current_observation
                    if current is None or current['id'] != observation.extra.get('evidence_id'):
                        raise ValueError('Use the exact current observation')
                    if name == 'compare_relative_depth':
                        from .vision.depth_tool import inspect
                    else:
                        from .vision.screen_direction_tool import inspect
                    return MotionOutcome(chunk=None, repairable=False, tool_result=inspect(self.research, arguments))
                if name=='measure_grasp_offset':
                    from .wrist_guidance import inspect
                    if self.research.current_observation['id']!=observation.extra['evidence_id']:
                        raise ValueError('Use the exact current observation')
                    return MotionOutcome(chunk=None,repairable=False,tool_result=inspect(self.research,arguments))
                if name=='inspect_rgb':
                    from .rgb_views import inspect
                    return MotionOutcome(chunk=None,repairable=False,tool_result=inspect(self.research,arguments))
                from .plans import prepare,admit
                if name=='plan_motion':
                    from .harness_tools import validate_experience
                    from .rgb_views import validate_feedback
                    validate_feedback(arguments.get('feedback'),observation)
                    validate_experience(self.research,arguments)
                    camera=arguments.get('preview_camera')
                    if 'preview_camera' in arguments and (not isinstance(camera,str) or not 1<=len(camera)<=80):
                        raise ValueError('Choose one source camera name for the optional image')
                    plan_arguments={k:v for k,v in arguments.items() if k!='preview_camera'}
                    result=prepare(self,plan_arguments,observation)
                    parts=[]
                    if camera is not None:
                        from .path_overlay import preview_compiled
                        result['image_preview'],parts=preview_compiled(self,observation,camera)
                    content=json.dumps(result)
                    if parts:
                        content=[{'type':'text','text':content},*parts]
                    return MotionOutcome(chunk=None,repairable=False,tool_result=content)
                selected=admit(self,arguments,observation)
                use=self._decision_question_use(decision_use,tool=name)
                if use:selected.plan['decision_question_use']=use
                self.research.queue_next_experience(question,wait_for_motion=True)
                return MotionOutcome(chunk=selected,tool_result='Cached plan approved; no commands executed yet')
            except (ValueError,TypeError,KeyError) as error:return self._repair(str(error))
        if name=='move_eef_stages':return self._repair('Use plan_motion then execute_plan for reviewed cached paths')
        if name=='move_eef' and self.research is not None:
            from .rgb_views import validate_feedback
            from .harness_tools import validate_experience
            try:
                feedback=validate_feedback(arguments.get('feedback'),observation)
                validate_experience(self.research,arguments)
            except (ValueError,TypeError,KeyError) as error:return self._repair(str(error))
        if name=='finish_task':
            if arguments.get('all_required_conditions_supported') is not True:
                return MotionOutcome(chunk=None,tool_result=json.dumps({
                    'status':'completion_claim_rejected','robot_actions':0,
                    'guidance':'A required condition remains unresolved. Continue from current evidence until all conditions are supported or the host reaches its limit.'}))
            source_id = observation.extra.get('evidence_id')
            if (not source_id or arguments.get('observation_id')!=source_id or
                    not isinstance(arguments.get('conclusion'),str) or not arguments['conclusion'].strip() or
                    not isinstance(arguments.get('uncertainty'),str)):
                return self._repair('Use the current observation ID, a supported conclusion and explicit uncertainty.')
            self._compiled_plan=None
            chunk=self._stop_chunk(name,{**arguments,'reason':arguments['conclusion']},observation)
            return MotionOutcome(chunk=chunk,tool_result=json.dumps({
                'status':'completion_claim_recorded','robot_actions':0,
                'qualification':'Controller interpretation; the host controls queue progression. No task outcome label.'}))
        if self.research is not None and name in self.research.perception.forbidden_tools:
            return MotionOutcome(chunk=None,repairable=False,tool_result='NEEDS_WORK: tool unavailable under the frozen perception profile; no action executed.')
        if name=='request_task_clarification':
            from .clarification import request
            try:result=request(self.research,arguments)
            except ValueError as error:result=json.dumps({'status':'NEEDS_WORK','reason':str(error),'executed_actions':0})
            return MotionOutcome(chunk=None,repairable=False,tool_result=result)
        if name=='query_body_history':
            return MotionOutcome(chunk=None,repairable=False,tool_result=self.research.query_body_history(arguments))
        if name=='view_case_witness':
            return MotionOutcome(chunk=None,repairable=False,tool_result=self.research.view_case_witness(arguments))
        if name == 'view_observed_interval':
            if getattr(self.research, 'source_archive', None) is None:
                return MotionOutcome(chunk=None, repairable=False, tool_result='NEEDS_WORK: archive unavailable')
            from .experience.witness_access import read_tool

            request = {key: value for key, value in arguments.items() if key != 'attachment_updates'}
            parts = read_tool(self.research, request, self.research.archive_attempt)
            return MotionOutcome(chunk=None, repairable=False, tool_result=parts)
        planning_start=self.research.trace.sequence if self.research is not None else None
        outcome=super()._handle_motion(name,arguments,observation)
        if self.research is not None and question is not None:
            if name=='move_eef' and outcome.chunk is not None:
                self.research.queue_next_experience(question,wait_for_motion=True)
            elif name=='inspect_surface':
                try:
                    packet=json.loads(outcome.tool_result)
                    source=self.research.store.db.execute('SELECT kind,run,payload FROM evidence WHERE id=?',
                        (packet.get('evidence_id'),)).fetchone()
                    valid=(source is not None and source['kind']=='surface_inspection' and
                        source['run']==self.research.episode and
                        json.loads(source['payload']).get('before_observation_id')==observation.extra.get('evidence_id'))
                except (ValueError,AttributeError,TypeError):valid=False
                if valid:self.research.queue_next_experience(question,wait_for_motion=False)
        if name=='move_eef' and outcome.chunk is not None:
            self._next_feedback=feedback if self.research is not None else None
            strategy={k:arguments[k] for k in ('experience_basis','boundary_reason','feedback') if k in arguments}
            use=self._decision_question_use(decision_use,tool=name)
            if use:strategy['decision_question_use']=use
            outcome=replace(outcome,chunk=replace(outcome.chunk,meta={**outcome.chunk.meta,
                'execution_strategy':strategy}))
        if name=='hold' and outcome.chunk is not None and decision_use is not None:
            use=self._decision_question_use(decision_use,tool=name)
            if use:
                outcome=replace(outcome,chunk=replace(outcome.chunk,meta={**outcome.chunk.meta,
                    'execution_strategy':{'decision_question_use':use}}))
        if name=='move_eef' and outcome.chunk is None and decision_use is not None and not arguments.get('preview'):
            planning=getattr(self.research,'last_planning_result',None)
            if planning and planning['sequence']>planning_start:
                result=planning['data']
                if (result['policy_call_index']==self.calls and result['path_returned'] is False
                        and result['before_observation_id']==observation.extra.get('evidence_id')
                        and result['status'] not in ('','Success')):
                    self._decision_question_use(decision_use,tool=name,rejected_plan=planning['id'])
        if self.research is None or name not in ('move_eef','hold') or outcome.chunk is not None or outcome.repairable:
            return outcome
        if not any(arguments.get(k) for k in ('preview','max_duration_s','max_joint_travel_deg')):
            return outcome
        # Native planner/path refusals are plain text; preserve those outcomes.
        if not outcome.tool_result.startswith('{'):
            return outcome
        feedback=json.loads(outcome.tool_result)
        if feedback.get('status') not in ('preview','cost_limit_rejected'):
            return outcome
        before=observation.extra.get('evidence_id')
        if self.research.current_observation is None or before!=self.research.current_observation['id']:
            raise ValueError('Planning feedback requires the actual source observation')
        rows=self.research.store.db.execute(
            "SELECT id,kind,payload FROM evidence WHERE run=? AND sequence>? "
            "AND kind IN ('planning_result','path_validation') ORDER BY sequence",
            (self.research.episode,planning_start)).fetchall()
        if any(json.loads(row['payload'])['before_observation_id']!=before for row in rows):
            raise ValueError('Planning feedback sources must belong to this invocation and observation')
        from .trace import plain
        source=self.research.evidence('planning_feedback',{
            **feedback,'physics_steps':0,'before_observation_id':before,
            'dependencies':dict(self.research.dependencies),'policy_call_index':self.calls,
            'tool':name,'arguments':plain(arguments),
            'planning_refs':[row['id'] for row in rows if row['kind']=='planning_result'],
            'path_validation_refs':[row['id'] for row in rows if row['kind']=='path_validation'],
            'interpretation':'Computed from proposed joint commands at the source observation. '
                'No action was executed. Cost rejection is not planner failure, collision, '
                'physical infeasibility or a measured physical response.'})
        return replace(outcome,tool_result=json.dumps({**feedback,'evidence_id':source['id']}))
