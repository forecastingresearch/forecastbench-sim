import json,sys
d=json.load(sys.stdin).get("pods",[])   # REST v2: no live ssh address in a listing (rp.sh addr ID has it)
tot=0.0
for p in sorted(d,key=lambda p:(p.get("name",""),p.get("createdAt",""))):
    st=p.get("status","")
    if st in ("EXITED","ERROR","TERMINATED"): continue
    c=float(p.get("cost") or 0); tot+=c
    print("%-16s %-24s %-12s %3svcpu $%.3f/h %s" % (p.get("id",""),p.get("name",""),st,(p.get("cpu") or {}).get("vcpuCount",""),c,p.get("dataCenterId") or "-"))
print("-- running total $%.2f/h" % tot)
