from agymolden.dialog_hpc_monitor import parse_squeue_output


def test_parse_squeue_output():
    sample = (
        "JOBID|NAME|STATE|TIME|NODELIST(REASON)\n"
        "12345|orca_ts|RUNNING|01:12:04|node04\n"
        "12346|g16_opt|PENDING|00:00:00|(Priority)\n"
    )
    jobs = parse_squeue_output(sample)
    assert len(jobs) == 2
    assert jobs[0]["job_id"] == "12345"
    assert jobs[0]["state"] == "RUNNING"
    assert jobs[1]["nodelist"] == "(Priority)"
