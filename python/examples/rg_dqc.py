import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import qcns


def link_protocols():
    return qcns.QProtocolStack(l1_qprotocol=qcns.L1_EGP(),
                               l2_qprotocol=qcns.L2_NEC())

class Router(qcns.Node):
    
    def __init__(self, _id, _sim):
        super(Router, self).__init__(_id, _sim, False, qprotocols=link_protocols())
        
        self.routing_table = {1: 1, 2: 2}
        
    async def run(self):
        
        self.attempt_bell_pairs(2, 1)
        
        while 1:
        
            packet = await self.receive_packet()
            
            if packet.is_l1:
                self.handle_packet(packet)
                continue
            
            packet.dst = self.routing_table[packet.l3_dst]
            
            if not packet.l3_is_cf:
                while not self.l3_num_qubits(packet.dst, 0):
                    self.handle_packet(await self.receive_packet(layer=1))
                qubit_src = self.l3_retrieve_qubit(packet.src, 1)
                qubit_dst = self.l3_retrieve_qubit(packet.dst, 0)
                
                res = self.apply_gate('bsm', qubit_src, qubit_dst)
                
                packet.l3_update_es(res)
                
            packet.src = self.id
            
            self.send_packet(packet)

class Sender(qcns.Node):
    
    def __init__(self, _id, _sim, qubits):
        super(Sender, self).__init__(_id, _sim, qprotocols=link_protocols())
        
        self.qubits = {q._index: q for q in qubits}
    
    async def send_request(self):
        
        data_qubit = self.qubits[1]
        
        com_qubit = self.l3_retrieve_qubit(0, 0)
        
        self.apply_gate('CNOT', data_qubit, com_qubit)
        
        res = self.apply_gate('measure', com_qubit)
        
        packet = qcns.Packet(self.id, 0, l3_src=self.id, l3_dst=2, l3_requested=1, payload=[2, 'CNOT'])
        
        packet.l3_update_es(res)
        
        self.send_packet(packet)
        
        packet = await self.receive_packet(layer=5)
        
        if packet.l3_es_result[1][0]:
            self.apply_gate('Z', data_qubit)

    async def run(self):
        
        self.attempt_bell_pairs(0, 1)
        
        self.apply_gate('H', self.qubits[0])
        self.apply_gate('CNOT', self.qubits[0], self.qubits[1])

        # Dispatch generation acknowledgments before consuming a confirmed pair.
        while not self.l3_num_qubits(0, 0):
            self.handle_packet(await self.receive_packet(layer=1))
        
        await self.send_request()

class Receiver(qcns.Node):
    
    def __init__(self, _id, _sim, qubits):
        super(Receiver, self).__init__(_id, _sim, qprotocols=link_protocols())
    
        self.qubits = {q._index: q for q in qubits}
    
    async def receive_request(self):
        
        packet = await self.receive_packet(layer=5)
        
        data_qubit = self.qubits[packet.payload[0]]
        com_qubit = self.l3_retrieve_qubit(0, 1)
        
        if packet.l3_es_result[0][0]:
            self.apply_gate('X', com_qubit)
        
        self.apply_gate(packet.payload[1], com_qubit, data_qubit)
        
        self.apply_gate('H', com_qubit)
        res = self.apply_gate('measure', com_qubit, remove=True)
        
        packet.l3_update_es(2 * res, 0)
        packet.l3_set_cf()
        packet.l3_switch_src_dst()
        packet.reverse_hop()
        
        self.send_packet(packet)
    
    async def run(self):
        
        await self.receive_request()
        
        self.apply_gate('CNOT', self.qubits[2], self.qubits[3])
        
def build_experiment(*, backend='python', seed=7, num_qubits=4):
    """Build the example; additional data qubits stay idle for scaling studies."""
    if num_qubits < 4:
        raise ValueError('num_qubits must be at least 4')
    sim = qcns.Simulation(seed=seed, backend=backend)
    router = Router(0, sim)
    qsys = sim.create_qsystem(num_qubits)
    sender = Sender(1, sim, [qsys.qubit(0), qsys.qubit(1)])
    receiver = Receiver(2, sim, [qsys.qubit(2), qsys.qubit(3)])
    router.set_eqs_connection(sender)
    router.set_eqs_connection(receiver)
    return sim, sender, receiver


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('python', 'cpp'), default='python')
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--num-qubits', type=int, default=4)
    args = parser.parse_args()
    sim, _, _ = build_experiment(**vars(args))
    sim.run()


if __name__ == '__main__':
    main()
