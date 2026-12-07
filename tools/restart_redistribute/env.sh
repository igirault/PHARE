source ~/.zshrc.phare >/dev/null 2>&1
export PATH=/usr/lib64/openmpi/bin:$PATH
export LD_LIBRARY_PATH=/usr/lib64/openmpi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export WT=/var/home/girault/Documents/postdoc_lpp/dev/PHARE-redistribute
export PYTHONPATH=$WT:$WT/pyphare:$WT/build
