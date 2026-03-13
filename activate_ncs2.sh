#!/bin/bash
# Activa el entorno para usar el Intel NCS2 con OpenVINO
source /home/mobeye/Documents/IntelNS/ncs2_venv/bin/activate
source /opt/intel/openvino_2022.3.2/setupvars.sh
echo "NCS2 environment ready. Python: $(python --version)"
