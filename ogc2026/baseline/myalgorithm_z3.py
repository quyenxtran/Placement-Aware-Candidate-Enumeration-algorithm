# Alternative challenge entrypoint for the Z3-focused PACE variant.


def algorithm(prob_info, timelimit=60):
    import pace_algorithm_z3

    return pace_algorithm_z3.pace_algorithm_z3(prob_info, timelimit)

