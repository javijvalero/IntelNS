#!/bin/bash
# Lanza la interfaz web del NCS2 Vision Demo
cd "$(dirname "$0")"
source ncs2_venv/bin/activate
source /opt/intel/openvino_2022.3.2/setupvars.sh
echo ""
echo "  NCS2 Vision Demo"
echo "  http://$(hostname -I | awk '{print $1}'):8081"
echo ""
python webapp/server.py
