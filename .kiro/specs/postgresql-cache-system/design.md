# Design Document: PostgreSQL Cache System

## Overview

The PostgreSQL Cache System is designed as an optional, transparent caching layer for the 3W Toolkit ETL pipeline. It provides automatic caching of intermediate results from data processing steps (data loading, preprocessing, feature extraction) to significantly improve performance on subsequent pipeline runs with identical configurations and data.

The system integrates seamlessly with the existing BaseStep architecture, requiring no changes to existing pipeline code while providing substantial performance benefits for iterative model development workflows.

## Architecture

### High-Level Architecture

```mermaid
graph TB
    subgraph "3W Toolkit Pipeline"
        A[Pipeline] --> B[BaseStep]
        B --> C[Data Loading]
        B --> D[Preprocessing]
        B --> E[Feature Extraction]
    end
    
    subgraph "Cache System"
        F[CacheManager] --> G[CacheKeyGenerator]
        F --> H[PostgreSQLAdapter]
        F --> I[CacheMetadata]
        H --> J[(PostgreSQL Database)]
    end
    
    B -.-> F
    F -.-> J
    
    subgraph "Cache Tables"
        J --> K[cache_entries]
        J --> L[cache_metadata]
        J --> M[cache_dataframes]
    end
```

### Component Architecture

The cache system follows a layered architecture with clear separation of concerns:

1. **Cache Integration Layer**: Transparent integration with BaseStep
2. **Cache Management Layer**: Core caching logic and coordination
3. **Data Access Layer**: PostgreSQL-specific operations
4. **Storage Layer**: PostgreSQL database with optimized schema

## Components and Interfaces

### CacheManager

The central orchestrator for all cache operations.

```python
class CacheManager:
    def __init__(self, config: CacheConfig)
    def is_enabled(self) -> bool
    def get_cached_result(self, cache_key: str) -> Optional[Any]
    def store_result(self, cache_key: str, data: Any, metadata: CacheMetadata) -> bool
    def invalidate_cache(self, pattern: Optional[str] = None) -> int
    def get_cache_stats(self) -> CacheStats
    def cleanup_expired_entries(self) -> int
```

### CacheKeyGenerator

Generates deterministic cache keys based on step configuration and input data.

```python
class CacheKeyGenerator:
    def generate_key(self, step_name: str, config: dict, data_hash: str) -> str
    def hash_data(self, data: Any) -> str
    def hash_config(self, config: dict) -> str
```

### PostgreSQLAdapter

Handles all PostgreSQL-specific operations with connection pooling and error handling.

```python
class PostgreSQLAdapter:
    def __init__(self, connection_string: str, pool_size: int = 5)
    def store_dataframe(self, key: str, df: pd.DataFrame, metadata: dict) -> bool
    def retrieve_dataframe(self, key: str) -> Optional[pd.DataFrame]
    def store_object(self, key: str, obj: Any, metadata: dict) -> bool
    def retrieve_object(self, key: str) -> Optional[Any]
    def delete_entries(self, pattern: str) -> int
    def get_statistics(self) -> dict
```

### CacheConfig

Configuration class for cache system settings.

```python
@dataclass
class CacheConfig:
    enabled: bool = False
    connection_string: Optional[str] = None
    default_ttl_hours: int = 24
    max_cache_size_gb: int = 10
    compression_level: int = 6
    pool_size: int = 5
    async_operations: bool = True
```

### Enhanced BaseStep Integration

The BaseStep class will be enhanced with cache integration:

```python
class BaseStep(ABC):
    def __init__(self, config, cache_manager: Optional[CacheManager] = None):
        self.cache_manager = cache_manager
        
    def __call__(self, data):
        if self.cache_manager and self.cache_manager.is_enabled():
            cache_key = self._generate_cache_key(data)
            cached_result = self.cache_manager.get_cached_result(cache_key)
            if cached_result is not None:
                return cached_result
        
        # Execute normal processing
        result = self._execute_step(data)
        
        if self.cache_manager and self.cache_manager.is_enabled():
            self.cache_manager.store_result(cache_key, result, self._get_metadata())
            
        return result
```

## Data Models

### Database Schema

#### cache_entries Table
```sql
CREATE TABLE cache_entries (
    cache_key VARCHAR(64) PRIMARY KEY,
    step_name VARCHAR(100) NOT NULL,
    data_type VARCHAR(50) NOT NULL,
    data_size_bytes BIGINT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    expires_at TIMESTAMP WITH TIME ZONE,
    access_count INTEGER DEFAULT 0,
    last_accessed_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    config_hash VARCHAR(64) NOT NULL,
    toolkit_version VARCHAR(20) NOT NULL,
    compressed BOOLEAN DEFAULT FALSE
);

CREATE INDEX idx_cache_entries_step_name ON cache_entries(step_name);
CREATE INDEX idx_cache_entries_expires_at ON cache_entries(expires_at);
CREATE INDEX idx_cache_entries_created_at ON cache_entries(created_at);
```

#### cache_dataframes Table
```sql
CREATE TABLE cache_dataframes (
    cache_key VARCHAR(64) PRIMARY KEY REFERENCES cache_entries(cache_key) ON DELETE CASCADE,
    table_name VARCHAR(100) UNIQUE NOT NULL
);

CREATE INDEX idx_cache_dataframes_table_name ON cache_dataframes(table_name);
```

#### cache_objects Table
```sql
CREATE TABLE cache_objects (
    cache_key VARCHAR(64) PRIMARY KEY REFERENCES cache_entries(cache_key) ON DELETE CASCADE,
    object_data JSONB NOT NULL
);
```

### Data Storage Strategy

1. **DataFrames**: Stored using pandas.to_sql() in dedicated tables with names like `cached_df_{uuid}`
2. **Other Objects**: Serialized to JSON and stored in cache_objects table
3. **Metadata**: Stored in cache_entries table with indexing for efficient queries
4. **Compression**: Optional compression for large objects using gzip

## Correctness Properties

*A property is a characteristic or behavior that should hold true across all valid executions of a system-essentially, a formal statement about what the system should do. Properties serve as the bridge between human-readable specifications and machine-verifiable correctness guarantees.*

### Cache Key Generation and Uniqueness

Property 1: Deterministic cache key generation
*For any* pipeline step with identical configuration and input data, the cache key generation should always produce the same SHA-256 hash, and for any changes in step parameters or input data, different cache keys should be generated
**Validates: Requirements 2.1, 2.2, 2.3, 2.4, 2.5**

### Data Storage and Retrieval

Property 2: Pandas DataFrame storage round-trip
*For any* pandas DataFrame stored in cache, retrieving it using the cache key should return a DataFrame equivalent to the original
**Validates: Requirements 3.4, 3.6**

Property 3: Object serialization round-trip
*For any* non-DataFrame Python object stored in cache, retrieving it should return an object equivalent to the original after JSON serialization/deserialization
**Validates: Requirements 3.5, 3.7**

Property 4: Cache hit behavior
*For any* pipeline step with cached results available, executing the step should return the cached result without running the actual step logic
**Validates: Requirements 3.2, 3.3**

Property 5: Cache storage after execution
*For any* successfully executed pipeline step with caching enabled, the result should be automatically stored in cache with the correct cache key
**Validates: Requirements 3.1, 5.2**

### Cache Integration and Transparency

Property 6: Transparent cache integration
*For any* BaseStep execution with caching enabled, cache lookup should occur before step execution and cache storage should occur after successful execution
**Validates: Requirements 5.1, 5.2**

Property 7: Disabled cache transparency
*For any* pipeline execution with caching disabled, the behavior should be identical to execution without any cache system present
**Validates: Requirements 1.3, 5.4, 5.5**

### Metadata and TTL Management

Property 8: Complete metadata recording
*For any* cache entry stored, all required metadata (timestamp, step name, data size, config hash, toolkit version) should be recorded correctly
**Validates: Requirements 4.1, 4.2**

Property 9: TTL expiration behavior
*For any* cache entry with expired TTL, it should not be returned during cache lookups and should be removed during cleanup operations
**Validates: Requirements 4.4, 4.5**

### Database Schema and Operations

Property 10: Automatic schema creation
*For any* cache system initialization with an empty database, all required tables and indexes should be created automatically
**Validates: Requirements 6.1, 6.2**

Property 11: Cache invalidation completeness
*For any* cache invalidation operation (clear all, clear by step, clear expired), the specified entries should be completely removed from the database
**Validates: Requirements 7.1, 7.2, 7.3, 7.4**

### Error Handling and Resilience

Property 12: Cache failure resilience
*For any* cache operation failure (connection, storage, retrieval), the pipeline execution should continue normally and appropriate errors should be logged
**Validates: Requirements 8.1, 8.2, 8.3, 8.5**

Property 13: Connection recovery
*For any* database connection loss during execution, the cache system should attempt reconnection and continue operating or gracefully disable caching
**Validates: Requirements 8.4**

### Performance and Configuration

Property 14: Configuration support
*For any* configurable cache setting (TTL, size limits, compression levels), the system should apply and enforce the configured values correctly
**Validates: Requirements 10.1, 10.2, 10.4**

Property 15: Performance optimizations
*For any* cache operation, connection pooling should be used and large data should be compressed when configured
**Validates: Requirements 9.1, 9.3**

Property 16: Metrics and monitoring
*For any* cache operations performed, appropriate metrics (hit rates, storage usage, latencies) and log messages should be generated
**Validates: Requirements 10.3, 10.5**

## Error Handling

### Connection Management
- **Connection Pool Exhaustion**: Implement queue-based waiting with timeout
- **Database Unavailability**: Graceful degradation to non-cached execution
- **Schema Incompatibility**: Clear error messages with migration guidance
- **Permission Issues**: Detailed error reporting for database access problems

### Data Integrity
- **Serialization Failures**: Fallback to normal execution with error logging
- **Corruption Detection**: Checksum validation for cached data
- **Version Compatibility**: Toolkit version checking for cached entries
- **Concurrent Access**: Proper locking mechanisms for cache operations

### Resource Management
- **Memory Constraints**: Streaming for large DataFrames
- **Disk Space**: Automatic cleanup when storage limits are reached
- **Connection Leaks**: Proper connection lifecycle management
- **Transaction Rollback**: Atomic cache operations with rollback on failure

## Testing Strategy

### Dual Testing Approach
The testing strategy combines unit tests for specific functionality with property-based tests for comprehensive validation:

**Unit Tests Focus:**
- Database connection establishment and error scenarios
- Schema creation and migration logic
- Specific serialization/deserialization cases
- Configuration validation and edge cases
- Integration points with existing pipeline components

**Property-Based Tests Focus:**
- Cache key generation across diverse inputs and configurations
- Round-trip data integrity for various data types and sizes
- Cache behavior under different pipeline execution scenarios
- Error resilience across various failure modes
- Performance characteristics under different loads

**Property Test Configuration:**
- Minimum 100 iterations per property test
- Each property test references its design document property
- Tag format: **Feature: postgresql-cache-system, Property {number}: {property_text}**
- Use hypothesis library for Python property-based testing
- Generate diverse test data including edge cases (empty DataFrames, large objects, special characters)

**Integration Testing:**
- End-to-end pipeline execution with caching enabled/disabled
- Multi-step pipeline caching scenarios
- Concurrent access patterns
- Database failover and recovery scenarios
- Performance benchmarking against non-cached execution

**Database Testing:**
- PostgreSQL-specific functionality testing
- Connection pooling behavior validation
- Transaction isolation and consistency
- Index performance verification
- Storage space management testing