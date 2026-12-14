module

public import Difftest
public import RegistrationLog.HardwareDifftest

@[expose] public section

def main : IO Unit := Difftest.serve (Difftest.table RegistrationLog.HardwareDifftest.table)
