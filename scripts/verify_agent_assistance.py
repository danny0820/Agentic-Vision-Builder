"""Run the Agent V1 deterministic service checks in isolated processes."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', choices=('context', 'results', 'intent', 'execution', 'chat', 'all'), default='all')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    cases = ('context', 'results', 'intent', 'execution', 'chat') if args.case == 'all' else (args.case,)
    for case in cases:
        if case == 'chat':
            for script in ('verify_agent_chat.py', 'verify_agent_chat_api.py'):
                subprocess.run([sys.executable, str(root / 'scripts' / script)], cwd=root, check=True)
            continue
        script = 'verify_agent_context.py' if case in ('context', 'results') else 'verify_agent_execution.py'
        subprocess.run([sys.executable, str(root / 'scripts' / script), '--case', case], cwd=root, check=True)
    print(f'Agent assistance: PASS {", ".join(cases)}')


if __name__ == '__main__':
    main()
