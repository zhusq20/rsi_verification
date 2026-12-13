"""Print parquet schema and a few rows (data only). Usage: python3 -I pq_schema.py file.parquet [filter_col=value]"""
import sys, pyarrow.parquet as pq
t=pq.read_table(sys.argv[1]); print(t.num_rows, t.schema)
df=t.to_pylist()
if len(sys.argv)>2:
    c,v=sys.argv[2].split('='); df=[r for r in df if str(r.get(c))==v]
print('filtered rows',len(df))
for r in df[:2]: print({k:(str(x)[:150]) for k,x in r.items()})
