obs = get_observation()
off = pick_up(obs.object, lift_by=obs.goal.z - obs.object.z + 4)
insert_held(obs.goal, unit_xy(obs.object - obs.goal), off)
