.PHONY: test eval demo action-demo fixtures run compare calibrate clean

test:
	python3 -m unittest discover -s tests -v

eval:
	python3 evals/run_evals.py

demo:
	python3 -m evalgate.cli run

run:
	python3 -m evalgate.cli run

compare:
	python3 -m evalgate.cli compare --candidate data/prompts/edits/r01_drop_billing.txt

calibrate:
	python3 -m evalgate.cli calibrate

action-demo:
	python3 evals/action_demo.py

fixtures:
	python3 evals/build_fixtures.py

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -rf .evalgate_cache evalgate-comment.md
