"""Executable programs do not call the teacher or read the event history."""

from dataclasses import dataclass, astuple
import json
import zlib

from .routing import transform


@dataclass
class Program:
    initial: int
    live: list
    front: list
    rules: list
    probes: list

    def packet(self):
        code = zlib.compress(json.dumps(astuple(self), separators=(",", ":")).encode(), 9)
        return len(code).to_bytes(2, "big")+code

    @classmethod
    def unpack(cls, code):
        if int.from_bytes(code[:2], "big") != len(code)-2:
            raise ValueError("missing program bytes")
        return cls(*json.loads(zlib.decompress(code[2:])))

    def start(self):
        return self.initial, [[] for _ in self.rules]

    def step(self, old, event):
        x, lanes = old
        y = self.live[event][x]
        route = self.front[event]
        if route is not None:
            k, table = route
            if lanes[k]:
                y = table[x][lanes[k][0]]
        return y, [transform(rules[event], values, x)
                   for rules, values in zip(self.rules, lanes, strict=True)]

    def save(self, state):
        live, lanes = state
        packet = bytearray([live])
        for row, (_, _, inputs, _, _) in zip(lanes, self.probes, strict=True):
            q = len(inputs)
            n = 0
            for x in row:
                n = n*q+x
            size = ((q**len(row)-1).bit_length()+7)//8
            packet.extend(len(row).to_bytes(2, "big"))
            packet.extend(n.to_bytes(size, "big"))
        return bytes(packet)

    def restore(self, packet):
        live, i = packet[0], 1
        lanes = []
        for _, _, inputs, _, _ in self.probes:
            q = len(inputs)
            d = int.from_bytes(packet[i:i+2], "big")
            size = ((q**d-1).bit_length()+7)//8
            n = int.from_bytes(packet[i+2:i+2+size], "big")
            row = [0]*d
            for j in reversed(range(d)):
                n, row[j] = divmod(n, q)
            if n:
                raise ValueError("invalid data")
            i += 2+size
            lanes.append(row)
        if i != len(packet):
            raise ValueError("wrong length")
        return live, lanes
