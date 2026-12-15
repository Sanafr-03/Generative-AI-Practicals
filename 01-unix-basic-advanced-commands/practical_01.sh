#!/usr/bin/env bash
# Practical 1: Practice of UNIX Basic and Advanced Commands
set -e

# Create a workspace and sample CSV so every command can be demonstrated.
mkdir -p genai_lab/data genai_lab/results
cd genai_lab
cat > data/students.csv <<'CSV'
id,name,marks
1,Asha,88
2,Ravi,76
3,Meena,91
4,Karan,85
CSV

# ---------- Basic UNIX Commands ----------
pwd
ls -la
touch notes.txt
echo 'Generative AI Lab - Practical 1' > notes.txt
cat notes.txt
cat data/students.csv
cp notes.txt notes_backup.txt
mv notes_backup.txt results/
wc -l data/students.csv
head -n 2 data/students.csv
tail -n 2 data/students.csv

# ---------- Advanced UNIX Commands ----------
grep 'Meena' data/students.csv
grep -i 'karan' data/students.csv | cut -d',' -f2
sort -t',' -k3 -n data/students.csv
awk -F',' 'NR>1 {sum+=$3; n++} END {print "Average marks =", sum/n}' data/students.csv
sed 's/Ravi/Rohit/g' data/students.csv
chmod 755 notes.txt && ls -l notes.txt
find . -name '*.csv'
grep -v '^id' data/students.csv | sort -t',' -k3 -nr | head -1
tar -czf backup.tar.gz data results
