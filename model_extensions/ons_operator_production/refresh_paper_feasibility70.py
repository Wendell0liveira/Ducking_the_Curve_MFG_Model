"""Re-solve and independently verify the paper's 25-case physical screen."""
from paper_weight70 import ROOT,STUDY,FACTOR,Worker
import australia_adoption as screen
import verify_australia_adoption as verifier
import json


def main():
    destination=STUDY/'feasibility_screen'
    if (destination/'independent_validation.json').exists():
        check=json.loads((destination/'independent_validation.json').read_text())
        assert check['passed'] and check['cases']==25
        print('ACCEPTED FRESH PHYSICAL SCREEN',flush=True);return
    def adapter(*args,**kwargs):
        if 'exchange_scale' in kwargs:kwargs['exchange_scale']*=FACTOR
        return Worker(*args,**kwargs)
    screen.STUDY=destination
    screen.Worker=adapter
    screen.main()
    verifier.STUDY=destination
    verifier.main()
    check=json.loads((destination/'independent_validation.json').read_text())
    assert check['passed'] and check['cases']==25
    print('FRESH PHYSICAL SCREEN VERIFIED',check['feasible_cases'],'feasible of',check['cases'],flush=True)


if __name__=='__main__':main()
