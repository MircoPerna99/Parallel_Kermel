python3 -m venv venv          
source venv/bin/activate
pip3 install matplotlib numpy mpi4py

mpiexec -n 4 python3 Kernel.py