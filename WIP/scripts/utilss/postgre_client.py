from sqlalchemy import create_engine, text
import pandas as pd

from utilss.queries import QUERY_NULL_QUE_SE_REPETEM, QUERY_POCOS_POR_EVENTO


class PostgreClient:
    def __init__(self, database_uri="postgresql://tooledukit:tooledukit123@localhost:5433/tooledukit"):
        self._database_uri = database_uri
        self._engine = create_engine(database_uri)

    def execute_query(self, query, params=None):
        with self._engine.connect() as connection:
            result = connection.execute(text(query), params or {})
            return result.fetchall()
    
    def execute_query_return_df(self, query, params=None):
        with self._engine.connect() as connection:
            df = pd.read_sql(text(query), connection, params=params or {})
            return df
    
    def get_engine(self):
        return self._engine
    
    def get_columns_names(self, table_name):
        with self._engine.connect() as connection:
            # Pegar nomes das colunas
            df_cols = pd.read_sql(f"SELECT * FROM {table_name} LIMIT 1", connection)
            variable_columns = [col for col in df_cols.columns if col not in ['event_id', 'well_id', 'instance']]
            return variable_columns
    
    # READ OPERATIONS BUILT-IN
    def view_results(self):
        print("\n" + "="*80)
        print("AMOSTRA DOS DADOS NA TABELA")
        print("="*80)
        with self._engine.connect() as connection:
            df_sample = pd.read_sql("SELECT * FROM null_percentage_analysis LIMIT 5", connection)
            print(f"\nColunas disponíveis: {list(df_sample.columns)}")
            print(f"Total de colunas: {len(df_sample.columns)}\n")
            print(df_sample.to_string())
            
            # Armazenar colunas de variáveis (excluindo event_id, well_id, instance)
            variable_columns = [col for col in df_sample.columns if col not in ['event_id', 'well_id', 'instance']]
            print(f"\nVariáveis disponíveis ({len(variable_columns)}): {variable_columns}")
            

    def verify_if_variables_repeat_by_well(self):


        print("\n" + "="*80)
        print("1. ANÁLISE: PADRÃO DE VARIÁVEIS NULL POR POÇO")
        print("="*80)
        print("Objetivo: Verificar quantos eventos e instâncias cada poço possui")
        print("Colunas: well_id, num_eventos, num_instancias, eventos")
        print("-"*80)

        df_pocos = self.execute_query_return_df(QUERY_NULL_QUE_SE_REPETEM)
        print(f"\nTotal de poços analisados: {len(df_pocos)}\n")
        print(df_pocos.to_string())
            
            
    def wich_wells_appear_in_each_event(self):


        print("\n" + "="*80)
        print("2. ANÁLISE: POÇOS POR TIPO DE EVENTO")
        print("="*80)
        print("Objetivo: Identificar quais poços aparecem em cada tipo de evento")
        print("Colunas: event_id, num_pocos, num_instancias, pocos")
        print("-"*80)

        df_eventos = self.execute_query_return_df(QUERY_POCOS_POR_EVENTO)
        print(f"\nTotal de eventos analisados: {len(df_eventos)}\n")
        for _, row in df_eventos.iterrows():
            print(f"\n📊 Evento {row['event_id']}:")
            print(f"   • Número de poços: {row['num_pocos']}")
            print(f"   • Número de instâncias: {row['num_instancias']}")
            print(f"   • Poços: {row['pocos'][:10]}{'...' if len(row['pocos']) > 10 else ''}")
            
            
    def reliable_variables_by_event(self, null_threshold=5.0):
        variable_columns = self.get_columns_names('null_percentage_analysis')
        # Criar query dinâmica com as colunas reais
        query_variaveis_confiaveis = f"""
        WITH unpivoted AS (
            SELECT 
                event_id,
                {', '.join([f"'{col}' as column_name, COALESCE(\"{col}\", 0) as null_pct" for col in variable_columns])}
            FROM null_percentage_analysis
        ),
        long_format AS (
            {' UNION ALL '.join([f"SELECT event_id, '{col}' as column_name, COALESCE(\"{col}\", 0) as null_pct FROM null_percentage_analysis" for col in variable_columns])}
        )
        SELECT 
            event_id,
            column_name,
            AVG(null_pct) as avg_null_pct,
            MIN(null_pct) as min_null_pct,
            MAX(null_pct) as max_null_pct,
            COUNT(*) as num_instancias
        FROM long_format
        GROUP BY event_id, column_name
        HAVING AVG(null_pct) < {null_threshold}
        ORDER BY event_id, avg_null_pct;
        """
        print(query_variaveis_confiaveis)
        print("\n" + "="*80)
        print("3. ANÁLISE: VARIÁVEIS CONFIÁVEIS POR EVENTO")
        print("="*80)
        print("Objetivo: Identificar variáveis com baixa porcentagem de valores NULL (<5%)")
        print("Colunas: event_id, column_name, avg_null_pct, min_null_pct, max_null_pct, num_instancias")
        print("-"*80)

        with self._engine.connect() as connection:
            df_confiaveis = pd.read_sql(query_variaveis_confiaveis, connection)
            
            if len(df_confiaveis) > 0:
                for event_id in sorted(df_confiaveis['event_id'].unique()):
                    df_event = df_confiaveis[df_confiaveis['event_id'] == event_id]
                    print(f"\n📊 Evento {event_id}: {len(df_event)} variáveis confiáveis")
                    print(df_event[['column_name', 'avg_null_pct', 'min_null_pct', 'max_null_pct', 'num_instancias']].to_string(index=False))
            else:
                print("\n⚠️  Nenhuma variável confiável encontrada com critério NULL < 5%")

    def detailed_analitics_consistency_by_well(self):
        variable_columns = self.get_columns_names('null_percentage_analysis')
        query_consistencia_variaveis = f"""
        WITH long_format AS (
            {' UNION ALL '.join([f"SELECT event_id, well_id, '{col}' as column_name, COALESCE(\"{col}\", 0) as null_pct FROM null_percentage_analysis" for col in variable_columns])}
        )
        SELECT 
            event_id,
            well_id,
            COUNT(*) as num_instancias,
            column_name,
            AVG(null_pct) as avg_null_pct,
            STDDEV(null_pct) as std_null_pct
        FROM long_format
        GROUP BY event_id, well_id, column_name
        HAVING AVG(null_pct) < 5 AND (STDDEV(null_pct) < 1 OR STDDEV(null_pct) IS NULL)
        ORDER BY event_id, well_id, avg_null_pct;
        """
        
        
        print(query_consistencia_variaveis)
        print("\n" + "="*80)
        print("4. ANÁLISE: VARIÁVEIS CONSISTENTES POR POÇO E EVENTO")
        print("="*80)
        print("Objetivo: Variáveis confiáveis com baixa variação (NULL<5%, STDDEV<1%)")
        print("Colunas: event_id, well_id, num_instancias, column_name, avg_null_pct, std_null_pct")
        print("-"*80)

        with self._engine.connect() as connection:
            df_consistentes = pd.read_sql(query_consistencia_variaveis, connection)
            
            if len(df_consistentes) > 0:
                for event_id in sorted(df_consistentes['event_id'].unique()):
                    df_event = df_consistentes[df_consistentes['event_id'] == event_id]
                    print(f"\n📊 Evento {event_id}:")
                    
                    for well_id in sorted(df_event['well_id'].unique()):
                        df_well = df_event[df_event['well_id'] == well_id]
                        num_inst = df_well['num_instancias'].iloc[0]
                        print(f"\n   🔹 Poço {well_id} ({num_inst} instâncias):")
                        print(df_well[['column_name', 'avg_null_pct', 'std_null_pct']].to_string(index=False, header=True))
            else:
                print("\n⚠️  Nenhuma variável consistente encontrada")