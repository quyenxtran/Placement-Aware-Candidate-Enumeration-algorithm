# Alternative challenge entrypoint for the Z2-focused PACE variant.


def algorithm(prob_info, timelimit=60):
    import pace_algorithm_z2

    return pace_algorithm_z2.pace_algorithm_z2(prob_info, timelimit)

