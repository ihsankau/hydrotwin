import re
p = "pointcept/datasets/__init__.py"
keep = {"defaults", "builder", "utils", "dataloader", "transform"}
out, skipping = [], False
for line in open(p + ".orig"):
    if skipping:                                   # inside a "( ... )" import we are switching off
        out.append("# (off on KAU HPC) " + line)
        skipping = ")" not in line
        continue
    m = re.match(r"\s*from \.(\w+) import", line)
    if m and m.group(1) not in keep:
        out.append("# (off on KAU HPC) " + line)
        skipping = "(" in line and ")" not in line
    else:
        out.append(line)
open(p, "w").write("".join(out))
print("".join(out))
