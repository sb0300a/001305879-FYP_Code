import uuid
import pandas as pd
import networkx as nx


def loadData(fp):
    # load the forensic CSV and run it through cleanup
    # normalisation
    df = pd.read_csv(fp, low_memory=False)
    return _cleanup(df)


def _cleanup(df):
    # standardise column names & extract expected fields
    # rows w unparseable timestamps dropped

    d = df.copy()
    d.columns = d.columns.astype(str).str.strip()

    tcol = 'timestamp' if 'timestamp' in d.columns else 'datetime'
    d['timestampNorm'] = pd.to_datetime(d[tcol], errors='coerce', utc=True)
    d = d.dropna(subset=['timestampNorm'])

    # add optional columns: might not be present in all datasets
    for col in ['user', 'process', 'parentPid', 'logonId']:
        if col not in d.columns:
            d[col] = None

    # use id column if available
    # otherwise generate UUIDs
    d['eventIdNorm'] = (
        d['id'].astype(str) if 'id' in d.columns
        else [f"event_{i}" for i in range(len(d))]
    )

    # filter to user generated events only if the column exists
    if 'dir_user' in d.columns:
        d = d[d['dir_user'] == 1]

    # strip MFT metadata entries: structural filesystem noise
    if 'file_path' in d.columns:
        d = d[~d['file_path'].astype(str).str.contains(r'\$MFT', na=False)]

    # map MACB flag columns to a single eventType string
    # priority order: C > M > B > A (match Plaso precedence)
    d['eventTypeNorm'] = 'file_event'
    if 'C' in d.columns: d.loc[d['C'] == 1, 'eventTypeNorm'] = 'file_create'
    if 'M' in d.columns: d.loc[d['M'] == 1, 'eventTypeNorm'] = 'file_modify'
    if 'B' in d.columns: d.loc[d['B'] == 1, 'eventTypeNorm'] = 'metadata_change'
    if 'A' in d.columns: d.loc[d['A'] == 1, 'eventTypeNorm'] = 'file_access'

    return pd.DataFrame({
        'eventId':      d['eventIdNorm'],
        'timestamp':    d['timestampNorm'],
        'eventType':    d['eventTypeNorm'],
        'filePath':     d.get('file_path'),
        'fileName':     d.get('name'),
        'directory':    d.get('directory'),
        'fileSize':     d.get('file_size'),
        'isDocument':   d.get('file_documents'),
        'isExecutable': d.get('file_executable'),
        'user':         d.get('user'),
        'process':      d.get('process'),
        'parentPid':    d.get('parent_pid'),
        'logonId':      d.get('logon_id'),
    })

def buildGraph(df):
    # construct directed multi-relational event graph from cleaned DataFrame
    # edge types added in separate passes
    # chronological: global temporal ordering across all events
    # sameFile: artefact lifecycle
    # sameDirectoryBurst: bulk operations within the same directory in <=15s
    # tested during protoyping: 10s, 15s, 30s
    # processSequence: causal chain within single process

    # override eventType labels for filename patterns Plaso does not natively classify

    G = nx.MultiDiGraph()

    # add nodes
    for row in df.itertuples(index=False):
        G.add_node(
            row.eventId,
            eventType=row.eventType,
            timestamp=row.timestamp,
            filePath=row.filePath,
            fileName=row.fileName,
            directory=row.directory,
            fileSize=row.fileSize,
            filef=getattr(row, 'filef', None),
            typef=getattr(row, 'typef', None),
            isDocument=row.isDocument,
            isExecutable=row.isExecutable,
            user=row.user,
            process=row.process,
            parentPid=row.parentPid,
            logonId=row.logonId,
        )

        # override eventType for patterns Plaso classifies as generic file events
        fname = str(row.fileName).lower() if row.fileName else ""
        if "usb" in fname or "rm#" in fname:
            G.nodes[row.eventId]['eventType'] = "USB Connect"
        if "recycle" in fname:
            G.nodes[row.eventId]['eventType'] = "Recycle Bin"
        if "cloud" in fname or "google drive" in fname:
            G.nodes[row.eventId]['eventType'] = "Cloud Upload"
        if "copy" in str(row.eventType).lower():
            G.nodes[row.eventId]['eventType'] = "Data Copy"
        if "rename" in str(row.fileName).lower():
            G.nodes[row.eventId]['eventType'] = "File Rename"

    # edge pass 1: chronological
    ids = df.sort_values('timestamp', kind='stable')['eventId'].tolist()
    for i in range(len(ids) - 1):
        G.add_edge(ids[i], ids[i + 1], edgeType='chronological')

    # edge pass 2: same-file artefact lifecycle
    for _, g in df.groupby('filePath'):
        e = g.sort_values('timestamp', kind='stable')['eventId'].tolist()
        for i in range(len(e) - 1):
            G.add_edge(e[i], e[i + 1], edgeType='sameFile')

    # edge pass 3: directory burst
    for _, g in df.groupby('directory'):
        rows = list(g.sort_values('timestamp', kind='stable').itertuples(index=False))
        for i in range(len(rows) - 1):
            delta = abs(
                (rows[i + 1].timestamp - rows[i].timestamp).total_seconds()
            )
            if delta <= 15:
                G.add_edge(
                    rows[i].eventId,
                    rows[i + 1].eventId,
                    edgeType='sameDirectoryBurst'
                )

    # edge pass 4: process sequence
    for _, g in df.groupby('process'):
        e = g.sort_values('timestamp', kind='stable')['eventId'].tolist()
        for i in range(len(e) - 1):
            G.add_edge(e[i], e[i + 1], edgeType='processSequence')

    print(f"  Graph built: nodes: {G.number_of_nodes()}, edges: {G.number_of_edges()}")
#testttt
    # report edge type counts for verification
    from collections import Counter
    edge_types = Counter(d.get('edgeType', 'unknown') for _, _, d in G.edges(data=True))
    for etype, count in sorted(edge_types.items()):
        print(f"    {etype}: {count} edges")

    return G