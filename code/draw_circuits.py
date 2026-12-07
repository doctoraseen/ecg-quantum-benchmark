import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pennylane as qml

OUT="../results/figures"

# ---- VQC: 6 qubits, 2 layers (exact architecture from q3_quantum_rerun.make_vqc) ----
nq, nl = 6, 2
dev = qml.device("default.qubit", wires=nq)
@qml.qnode(dev)
def vqc(x, w):
    for i in range(nq):
        qml.RY(np.pi*x[i], wires=i)               # angle encoding
    for l in range(nl):
        for i in range(nq):
            qml.CNOT(wires=[i,(i+1)%nq])           # ring entangler
        for i in range(nq):
            qml.RY(w[l,i,0], wires=i)
            qml.RZ(w[l,i,1], wires=i)
    return [qml.expval(qml.PauliZ(i)) for i in range(nq)]
x=np.zeros(nq); w=np.zeros((nl,nq,2))
fig,ax=qml.draw_mpl(vqc, decimals=None, style="black_white")(x,w)
fig.suptitle("VQC: 6-qubit, 2-layer variational circuit (24 circuit params) + linear read-out to 4 logits (28 params)",
             fontsize=9)
fig.savefig(f"{OUT}/fig_vqc_circuit.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig_vqc_circuit.svg", bbox_inches="tight")
plt.close(fig)

# ---- QCNN: 8 qubits, 2 conv-pool layers (from make_qcnn) ----
nq2=8
dev2=qml.device("default.qubit", wires=nq2)
@qml.qnode(dev2)
def qcnn(x, w):
    for i in range(nq2):
        qml.RY(np.pi*x[i%len(x)], wires=i)
    idx=0; active=list(range(nq2))
    for _ in range(2):
        for a,bb in zip(active[::2], active[1::2]):
            qml.CRZ(w[idx], wires=[a,bb]); idx+=1   # convolution
            qml.RY(w[idx], wires=a); idx+=1
        active=active[::2]                           # pooling: keep even wires
    return [qml.expval(qml.PauliZ(i)) for i in active]
x2=np.zeros(nq2); w2=np.zeros(12)
fig,ax=qml.draw_mpl(qcnn, decimals=None, style="black_white")(x2,w2)
fig.suptitle("QCNN: 8-qubit, 2 conv-pool layers (12 circuit params) + linear read-out to 4 logits (12 params)",
             fontsize=9)
fig.savefig(f"{OUT}/fig_qcnn_circuit.png", dpi=300, bbox_inches="tight")
fig.savefig(f"{OUT}/fig_qcnn_circuit.svg", bbox_inches="tight")
plt.close(fig)

# text form of both circuits for verification
print("=== VQC ==="); print(qml.draw(vqc)(x,w))
print("\n=== QCNN ==="); print(qml.draw(qcnn)(x2,w2))
import os
for f in ["fig_vqc_circuit.png","fig_vqc_circuit.svg","fig_qcnn_circuit.png","fig_qcnn_circuit.svg"]:
    p=os.path.join(OUT,f); print(f, "OK" if os.path.exists(p) else "MISSING", os.path.getsize(p) if os.path.exists(p) else "")
