#!/usr/bin/env python3
"""
Script para extrair imagens base64 de arquivos markdown e salvá-las como arquivos.
"""
import re
import base64
import argparse
from pathlib import Path


def extract_base64_images(markdown_file, output_dir=None):
    """
    Extrai imagens base64 de um arquivo markdown e as salva como arquivos.
    
    Args:
        markdown_file: Caminho para o arquivo markdown
        output_dir: Diretório para salvar as imagens (padrão: mesmo diretório do markdown)
    """
    markdown_path = Path(markdown_file)
    
    if not markdown_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {markdown_file}")
    
    # Define diretório de saída
    if output_dir is None:
        output_dir = markdown_path.parent / "images"
    else:
        output_dir = Path(output_dir)
    
    output_dir.mkdir(exist_ok=True)
    
    # Lê o conteúdo do markdown
    content = markdown_path.read_text(encoding='utf-8')
    
    # Padrão para encontrar imagens base64
    # Formato: [image1]: <data:image/png;base64,iVBORw0KG...>
    pattern = r'\[([^\]]+)\]:\s*<data:image/([^;]+);base64,([^>]+)>'
    
    matches = re.findall(pattern, content)
    
    if not matches:
        print("Nenhuma imagem base64 encontrada.")
        return
    
    print(f"Encontradas {len(matches)} imagens base64")
    
    # Processa cada imagem
    for idx, (ref_name, img_format, base64_data) in enumerate(matches, 1):
        try:
            # Decodifica base64
            img_data = base64.b64decode(base64_data)
            
            # Nome do arquivo
            filename = f"{ref_name}.{img_format}"
            filepath = output_dir / filename
            
            # Salva a imagem
            filepath.write_bytes(img_data)
            print(f"  [{idx}] Salva: {filename} ({len(img_data)} bytes)")
            
            # Substitui no conteúdo
            old_pattern = f'[{ref_name}]: <data:image/{img_format};base64,{base64_data}>'
            new_pattern = f'[{ref_name}]: {output_dir.name}/{filename}'
            content = content.replace(old_pattern, new_pattern)
            
        except Exception as e:
            print(f"  [ERRO] Falha ao processar {ref_name}: {e}")
    
    # Salva o markdown atualizado
    output_markdown = markdown_path.parent / f"{markdown_path.stem}_updated{markdown_path.suffix}"
    output_markdown.write_text(content, encoding='utf-8')
    
    print(f"\nArquivo atualizado salvo em: {output_markdown}")
    print(f"Imagens salvas em: {output_dir}")


def main():
    parser = argparse.ArgumentParser(
        description='Extrai imagens base64 de arquivos markdown e as salva como arquivos.'
    )
    parser.add_argument(
        'markdown_file',
        help='Caminho para o arquivo markdown'
    )
    parser.add_argument(
        '-o', '--output-dir',
        help='Diretório para salvar as imagens (padrão: ./images)',
        default=None
    )
    
    args = parser.parse_args()
    
    try:
        extract_base64_images(args.markdown_file, args.output_dir)
    except Exception as e:
        print(f"Erro: {e}")
        return 1
    
    return 0


if __name__ == '__main__':
    exit(main())
