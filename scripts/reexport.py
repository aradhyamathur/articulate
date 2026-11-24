# quick: re-run build+validate+export from cached joints
import sys; sys.path.insert(0, '.')
from articulate.pipeline import Job
j = Job(sys.argv[1], sys.argv[2]); j.run()
