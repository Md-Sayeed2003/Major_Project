"""
generate_dataset.py
Generates a realistic synthetic CI/CD pipeline log dataset.
Run: python generate_dataset.py
Output: pipeline_logs.csv
"""

import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000

STAGES   = ['build', 'test', 'deploy']
BRANCHES = ['main', 'develop', 'feature', 'hotfix', 'release']

def generate():
    rows = []
    for i in range(N):
        stage  = np.random.choice(STAGES,   p=[0.35, 0.40, 0.25])
        branch = np.random.choice(BRANCHES, p=[0.30, 0.25, 0.25, 0.10, 0.10])

        # Base risk from branch/stage combination
        risk = 0.0
        if branch in ('hotfix', 'feature'): risk += 0.15
        if stage == 'deploy':               risk += 0.10

        # Correlated numerical features
        prev_failures = np.random.choice([0,1,2,3,4,5,6,7,8,9,10],
                                          p=[0.35,0.20,0.15,0.10,0.07,0.05,0.03,0.02,0.01,0.01,0.01])

        cpu = np.clip(np.random.normal(50 + risk*30 + prev_failures*2, 18), 5,  99)
        mem = np.clip(np.random.normal(48 + risk*25 + prev_failures*2, 16), 5,  98)
        tpr = np.clip(np.random.normal(85 - risk*30 - prev_failures*3, 12), 10, 100)
        bt  = np.clip(np.random.normal(200 + risk*180,  80), 20, 700)
        et  = np.clip(np.random.normal(120 + risk*100,  60), 10, 500)
        ua  = np.random.randint(1, 25)
        hour = np.random.randint(0, 24)
        day  = np.random.randint(0, 7)

        # Determine failure label
        score  = (cpu/100)*0.25 + (mem/100)*0.20 + ((100-tpr)/100)*0.30
        score += min(prev_failures/10, 1)*0.15 + (bt/700)*0.10
        score += 0.08 if (hour < 6 or hour > 22) else 0
        score += np.random.normal(0, 0.08)
        failure = int(score > 0.45)

        rows.append({
            'build_time':             round(bt,  2),
            'test_pass_rate':         round(tpr, 2),
            'cpu_usage':              round(cpu, 2),
            'memory_usage':           round(mem, 2),
            'branch':                 branch,
            'stage':                  stage,
            'execution_time':         round(et,  2),
            'previous_failure_count': int(prev_failures),
            'user_activity':          int(ua),
            'hour':                   int(hour),
            'day_of_week':            int(day),
            'failure':                int(failure),
        })

    df = pd.DataFrame(rows)
    print(f"Dataset shape : {df.shape}")
    print(f"Failure rate  : {df['failure'].mean()*100:.1f}%")
    print(df.describe().round(2))
    df.to_csv('pipeline_logs.csv', index=False)
    print("\nSaved → pipeline_logs.csv")
    return df

if __name__ == '__main__':
    generate()
