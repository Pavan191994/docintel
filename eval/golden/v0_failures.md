# v0 chunking — observed structure

Fixed 500-token chunks, no overlap. PostgreSQL 16 manual.

## What is NOT broken
Most chunks contain complete parameter definitions. Chunk 1203 holds
max_standby_archive_delay in full, including its 30-second default, plus two
further parameters. 500 tokens is generous for prose documentation.

## What IS broken
1. Boundary splits — chunk 1204 opens mid-sentence (" WAL receiver process is"),
   orphaned from the parameter it belongs to in 1203. Affects a minority of chunks.
2. Page-header noise — "Server Configuration" repeats at the start of many chunks.
3. Table flattening — not yet examined. Check the wage-order-style config tables.

## Status
Structural observations only. Nothing measured. Week 3 tests whether any of this
actually degrades answer accuracy.

## Raw evidence
 chunk_index |                                                 content                                                  
-------------+----------------------------------------------------------------------------------------------------------
        1203 | Server Configuration                                                                                    +
             | max_standby_archive_delay (integer)                                                                     +
             | When hot standby is active, this parameter determines how long the standby server should wait           +
             | before canceling standby queries that conflict with about-to-be-applied WAL entries, as described       +
             | in Section 27.4.2. max_standby_archive_delay applies when WAL data is being read                        +
             | from WAL archive (and is therefore not current). If this value is specified without units, it is taken  +
             | as milliseconds. The default is 30 seconds. A value of -1 allows the standby to wait forever for        +
             | conflicting queries to complete. This parameter can only be set in the postgresql.conf file             +
             | or on the server command line.                                                                          +
             | Note that max_standby_archive_delay is not the same as the maximum length of time                       +
             | a query can run before cancellation; rather it is the maximum total time allowed to apply any           +
             | one WAL segment's data. Thus, if one query has resulted in significant delay earlier in the WAL         +
             | segment, subsequent conflicting queries will have much less grace time.                                 +
             | max_standby_streaming_delay (integer)                                                                   +
             | When hot standby is active, this parameter determines how long the standby server should wait           +
             | before canceling standby queries that conflict with about-to-be-applied WAL entries, as described       +
             | in Section 27.4.2. max_standby_streaming_delay applies when WAL data is being re-                       +
             | ceived via streaming replication. If this value is specified without units, it is taken as milliseconds.+
             | The default is 30 seconds. A value of -1 allows the standby to wait forever for conflicting queries     +
             | to complete. This parameter can only be set in the postgresql.conf file or on the server                +
             | command line.                                                                                           +
             | Note that max_standby_streaming_delay is not the same as the maximum length of time                     +
             | a query can run before cancellation; rather it is the maximum total time allowed to apply WAL data      +
             | once it has been received from the primary server. Thus, if one query has resulted in significant       +
             | delay, subsequent conflicting queries will have much less grace time until the standby server has       +
             | caught up again.                                                                                        +
             | wal_receiver_create_temp_slot (boolean)                                                                 +
             | Specifies whether the WAL receiver process should create a temporary replication slot on the            +
             | remote instance when no permanent replication slot to use has been configured (using primary_s-         +
             | lot_name). The default is off. This parameter can only be set in the postgresql.conf file               +
             | or on the server command line. If this parameter is changed while the
        1204 |  WAL receiver process is                                                                                +
             | running, that process is signaled to shut down and expected to restart with the new setting.            +
             | wal_receiver_status_interval (integer)                                                                  +
             | Specifies the minimum frequency for the WAL receiver process on the standby to send informa-            +
             | tion about replication progress to the primary or upstream standby, where it can be seen using          +
             | the  pg_stat_replication view. The standby will report the last write-ahead log location                +
             | it has written, the last position it has flushed to disk, and the last position it has applied. This    +
             | parameter's value is the maximum amount of time between reports. Updates are sent each time             +
             | the write or flush positions change, or as often as specified by this parameter if set to a non-zero    +
             | value. There are additional cases where updates are sent while ignoring this parameter; for exam-       +
             | ple, when processing of the existing WAL completes or when synchronous_commit is set to                 +
             | remote_apply. Thus, the apply position may lag slightly behind the true position. If this value         +
             | is specified without units, it is taken as seconds. The default value is 10 seconds. This parameter     +
             | can only be set in the postgresql.conf file or on the server command line.                              +
             | hot_standby_feedback (boolean)                                                                          +
             | Specifies whether or not a hot standby will send feedback to the primary or upstream standby            +
             | about queries currently executing on the standby. This parameter can be used to eliminate query         +
             | cancels caused by cleanup records, but can cause database bloat on the primary for some work-           +
             | loads. Feedback messages will not be sent more frequently than once per wal_receiver_s-                 +
             | 637
(2 rows)

