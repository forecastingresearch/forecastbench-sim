"""Parser for Freeciv savegame files

This module extracts complete game state from Freeciv .sav files,
which contain data for ALL players without fog-of-war limitations.
"""

import io
import logging
import lzma
import re
import requests
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import subprocess

logger = logging.getLogger('freeciv_world.savegame_parser')

# ---------------------------------------------------------------------------
# Savegame coverage tracking (see FBSIM_REQUIRE_SAVEGAME_COVERAGE)
#
# Serialization silently degrading to the embassy-gated player view (because
# per-turn savegames were missing or unparseable) is what produced the "dark
# world" corpus. Every savegame extraction attempt is recorded here, keyed by
# recording_dir, so the serializer can stamp a `savegame_coverage` fraction
# into its metadata and hard-fail when coverage is incomplete.
# ---------------------------------------------------------------------------

# {recording_dir: {turn: 'parsed' | 'missing' | 'failed'}}
_savegame_coverage: Dict[str, Dict[int, str]] = {}


def reset_savegame_coverage(recording_dir: str) -> None:
    """Clear tracked savegame-extraction outcomes for a recording directory."""
    _savegame_coverage[str(recording_dir)] = {}


def note_savegame_status(recording_dir: str, turn: int, status: str) -> None:
    """Record the outcome of a savegame extraction attempt for one turn.

    A turn that ever parsed successfully stays 'parsed' (repeat calls for the
    same turn are common during serialization).
    """
    log = _savegame_coverage.setdefault(str(recording_dir), {})
    if log.get(turn) != 'parsed':
        log[turn] = status


def compute_savegame_coverage(recording_dir: str, expected_turns: List[int]) -> Dict[str, object]:
    """Compute the fraction of expected turns whose savegame parsed.

    Args:
        recording_dir: Recording directory the serialization ran over
        expected_turns: Turns the serialization covered (state turns)

    Returns:
        Dict with keys: coverage (float 0..1), expected (int), parsed (int),
        missing_turns (list), failed_turns (list). Turns never attempted are
        counted as missing.
    """
    log = _savegame_coverage.get(str(recording_dir), {})
    expected = sorted(set(expected_turns))
    parsed = [t for t in expected if log.get(t) == 'parsed']
    failed = [t for t in expected if log.get(t) == 'failed']
    missing = [t for t in expected if log.get(t) not in ('parsed', 'failed')]
    coverage = (len(parsed) / len(expected)) if expected else 0.0
    return {
        'coverage': coverage,
        'expected': len(expected),
        'parsed': len(parsed),
        'missing_turns': missing,
        'failed_turns': failed,
    }


def list_server_savegames(username: str, host: str = 'localhost', port: int = 8080) -> List[str]:
    """List savegames on the Freeciv server

    Args:
        username: Player username
        host: Server host
        port: Server port

    Returns:
        List of savegame names
    """
    try:
        url = f"http://{host}:{port}/listsavegames?username={username}"
        response = requests.post(url, timeout=5)
        if response.status_code == 200 and response.text:
            return [s.strip() for s in response.text.split(';') if s.strip()]
    except Exception as e:
        print(f"Warning: Could not list server savegames: {e}")
    return []


def decompress_savegame_content(savegame_content: bytes, filename: str) -> str:
    """Decompress savegame content

    Args:
        savegame_content: Raw savegame bytes
        filename: Filename (used to determine compression)

    Returns:
        Decompressed savegame content as string
    """
    if filename.endswith('.zst'):
        # Use the zstd binary when available, falling back to the pure-python
        # `zstandard` package. The fallback is load-bearing: pods without the
        # zstd binary previously made every .sav.zst unparseable, silently
        # degrading serialization to the embassy-gated player view.
        try:
            result = subprocess.run(
                ['zstd', '-d', '-c'],
                input=savegame_content,
                capture_output=True,
                check=True
            )
            return result.stdout.decode('utf-8')
        except (FileNotFoundError, OSError, subprocess.CalledProcessError) as e:
            logger.warning(
                f"zstd binary decompression unavailable/failed for {filename} "
                f"({e!r}); falling back to python zstandard")
            try:
                import zstandard
            except ImportError as import_err:
                raise RuntimeError(
                    f"Cannot decompress {filename}: zstd binary failed ({e!r}) "
                    f"and the python 'zstandard' package is not installed"
                ) from import_err
            # stream_reader handles frames without a content-size header
            # (zstd CLI default), which one-shot decompress() rejects.
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(io.BytesIO(savegame_content)) as reader:
                return reader.read().decode('utf-8')
    elif filename.endswith('.xz'):
        # Use the xz binary when available, falling back to stdlib lzma.
        try:
            result = subprocess.run(
                ['xz', '-d', '-c'],
                input=savegame_content,
                capture_output=True,
                check=True
            )
            return result.stdout.decode('utf-8')
        except (FileNotFoundError, OSError, subprocess.CalledProcessError) as e:
            logger.warning(
                f"xz binary decompression unavailable/failed for {filename} "
                f"({e!r}); falling back to python lzma")
            return lzma.decompress(savegame_content).decode('utf-8')
    else:
        # Uncompressed
        return savegame_content.decode('utf-8')


def get_local_savegames_dir(recording_dir: str) -> Path:
    """Get the local savegames directory path within the recordings directory

    Args:
        recording_dir: Path to the recordings directory (e.g., logs/recordings/username/)

    Returns:
        Path to the savegames subdirectory
    """
    savegames_dir = Path(recording_dir) / 'savegames'
    savegames_dir.mkdir(exist_ok=True)
    return savegames_dir


def find_local_savegame_for_turn(username: str, turn: int, recording_dir: str) -> Optional[str]:
    """Find a locally cached savegame for a specific turn

    Args:
        username: Player username
        turn: Turn number
        recording_dir: Path to the recordings directory

    Returns:
        Savegame filename if found, None otherwise
    """
    savegames_dir = get_local_savegames_dir(recording_dir)

    # Pattern: username_T{turn}_*.sav*
    # Try both turn and turn+1 (as final save after turn N may be labeled as N+1)
    for t in [turn, turn + 1]:
        pattern = f"{username}_T{t}_*"
        matches = list(savegames_dir.glob(pattern))
        if matches:
            # Return the most recent (sort by name, which includes timestamp)
            return sorted(matches)[-1].name

    return None


def load_local_savegame(savegame_name: str, recording_dir: str) -> Optional[Tuple[bytes, str]]:
    """Load a savegame from the local recordings directory

    Args:
        savegame_name: Name of the savegame file
        recording_dir: Path to the recordings directory

    Returns:
        Tuple of (content_bytes, filename) if found, None otherwise
    """
    savegames_dir = get_local_savegames_dir(recording_dir)

    # Try to find matching file (may have different extensions)
    for ext in ['', '.sav', '.sav.xz', '.sav.zst']:
        # Try exact match first
        filepath = savegames_dir / f"{savegame_name}{ext}"
        if filepath.exists():
            with open(filepath, 'rb') as f:
                return (f.read(), filepath.name)

        # Also try without the extension if savegame_name already has one
        if savegame_name.endswith('.sav'):
            base_name = savegame_name.rsplit('.sav', 1)[0]
            filepath = savegames_dir / f"{base_name}{ext}"
            if filepath.exists():
                with open(filepath, 'rb') as f:
                    return (f.read(), filepath.name)

    return None


def download_all_savegames_from_docker(username: str, recording_dir: str, container_name: str = 'freeciv-web') -> tuple[int, int, int]:
    """Download all savegames directly from Docker container

    This function lists all savegame files in the Docker container and downloads
    them to the local recordings directory. It skips files that already exist locally.

    Args:
        username: Player username
        recording_dir: Path to recordings directory
        container_name: Docker container name (default: 'freeciv-web')

    Returns:
        Tuple of (downloaded_count, skipped_count, failed_count)
    """
    # Create savegames directory
    savegames_dir = get_local_savegames_dir(recording_dir)

    # List files in Docker container
    docker_path = f"/var/lib/tomcat10/webapps/data/savegames/{username}"

    list_cmd = ['docker', 'exec', container_name, 'ls', docker_path]
    result = subprocess.run(list_cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"Error listing Docker savegames: {result.stderr}")
        return (0, 0, 0)

    files = [f.strip() for f in result.stdout.strip().split('\n') if f.strip()]

    if not files:
        print(f"No savegames found in Docker container")
        return (0, 0, 0)

    # Download each file
    downloaded = 0
    skipped = 0
    failed = 0

    for filename in files:
        # Skip if already downloaded
        local_file = savegames_dir / filename
        if local_file.exists():
            skipped += 1
            continue

        # Read file from container
        file_path = f"{docker_path}/{filename}"
        cat_cmd = ['docker', 'exec', container_name, 'cat', file_path]
        result = subprocess.run(cat_cmd, capture_output=True)

        if result.returncode == 0:
            # Save to local directory
            with open(local_file, 'wb') as f:
                f.write(result.stdout)
            downloaded += 1
        else:
            failed += 1

    return (downloaded, skipped, failed)


def parse_city_production(savegame_content: str) -> Dict[int, Dict[str, float]]:
    """Parse city production data from savegame

    The savegame contains complete production data for all players' cities,
    bypassing the fog-of-war limitations in client recordings.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to aggregated production:
        {
            player_id: {
                'food': estimated_food_production,
                'shields': actual_shield_production,
                'trade': estimated_trade_production
            }
        }
    """
    production = {}

    # Find all player sections
    player_sections = re.finditer(r'\[player(\d+)\]', savegame_content)

    for player_match in player_sections:
        player_id = int(player_match.group(1))
        player_start = player_match.end()

        # Find the next section (or end of file)
        next_section = savegame_content.find('\n[', player_start)
        if next_section == -1:
            player_content = savegame_content[player_start:]
        else:
            player_content = savegame_content[player_start:next_section]

        # Find city schema definition
        # c={"y","x","id",...,"size","food_stock","shield_stock","last_turns_shield_surplus",...}
        schema_match = re.search(r'c=\{([^}]+)\}', player_content)
        if not schema_match:
            continue

        # Parse schema to find indices
        schema = schema_match.group(1).replace('"', '').split(',')

        # Find indices for production metrics
        try:
            size_idx = schema.index('size')
            shield_surplus_idx = schema.index('last_turns_shield_surplus')
        except ValueError:
            continue

        # Extract city data lines
        # Cities are stored as comma-separated values after the schema
        # Find lines that look like city data (start with coordinates)
        city_lines = re.findall(r'\n(\d+,\d+,\d+,[^\n]+)', player_content)

        total_food = 0.0
        total_shields = 0.0
        total_trade = 0.0

        for city_line in city_lines:
            # Parse CSV carefully, handling quoted strings
            values = []
            current = ""
            in_quotes = False
            for char in city_line:
                if char == '"':
                    in_quotes = not in_quotes
                elif char == ',' and not in_quotes:
                    values.append(current)
                    current = ""
                else:
                    current += char
            values.append(current)  # Add last value

            if len(values) <= max(size_idx, shield_surplus_idx):
                continue

            try:
                # Get city size
                city_size = int(values[size_idx])

                # Get actual shield production from last_turns_shield_surplus
                shield_production = int(values[shield_surplus_idx])
                total_shields += shield_production

                # Estimate food and trade based on city size
                # Average city produces ~2 food per citizen
                total_food += city_size * 2.0
                # Average city produces ~1 trade per citizen
                total_trade += city_size * 1.0

            except (ValueError, IndexError):
                continue

        production[player_id] = {
            'food': total_food,
            'shields': total_shields,
            'trade': total_trade
        }

    return production


def parse_player_nations(savegame_content: str) -> Dict[int, int]:
    """Parse player nation IDs from savegame

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to nation_id
    """
    player_nations = {}

    # Find all player sections
    player_sections = re.finditer(r'\[player(\d+)\](.*?)\n\[', savegame_content, re.DOTALL)

    for player_match in player_sections:
        player_id = int(player_match.group(1))
        player_content = player_match.group(2)

        # Extract nation ID
        nation_match = re.search(r'nation="?([^"\n]+)"?', player_content)
        if nation_match:
            nation_str = nation_match.group(1)
            # Nation can be either a name (string) or ID (number)
            # For now, try to extract it as is - we'll handle lookup later
            player_nations[player_id] = nation_str

    return player_nations


def parse_player_science(savegame_content: str) -> Dict[int, Dict[str, any]]:
    """Parse science and technology data from savegame

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to science data:
        {
            player_id: {
                'science_per_turn': int,
                'techs_known': int,
                'researching': str,
                'research_bulbs': int
            }
        }
    """
    science_data = {}

    # Find all player sections
    player_sections = re.finditer(r'\[player(\d+)\](.*?)\n\[', savegame_content, re.DOTALL)

    for player_match in player_sections:
        player_id = int(player_match.group(1))
        player_content = player_match.group(2)

        # Extract science rate
        science_match = re.search(r'rates\.science=(\d+)', player_content)
        science_per_turn = int(science_match.group(1)) if science_match else 0

        # Extract bulbs from last turn
        bulbs_match = re.search(r'research\.bulbs_last_turn=(\d+)', player_content)
        bulbs_last_turn = int(bulbs_match.group(1)) if bulbs_match else 0

        science_data[player_id] = {
            'science_per_turn': science_per_turn,
            'research_bulbs': bulbs_last_turn,
            'techs_known': 0,  # Will be filled from research section
            'researching': None  # Will be filled from research section
        }

    # Parse research section for technology counts
    research_match = re.search(r'\[research\](.*?)\ncount=', savegame_content, re.DOTALL)
    if research_match:
        research_content = research_match.group(1)

        # Find research schema
        schema_match = re.search(r'r=\{([^}]+)\}', research_content)
        if schema_match:
            schema = schema_match.group(1).replace('"', '').split(',')

            try:
                number_idx = schema.index('number')
                techs_idx = schema.index('techs')
                now_name_idx = schema.index('now_name')
            except ValueError:
                return science_data

            # Find research data lines
            research_lines = re.findall(r'\n(\d+,[^\n]+)', research_content)

            for line in research_lines:
                # Parse CSV
                values = []
                current = ""
                in_quotes = False
                for char in line:
                    if char == '"':
                        in_quotes = not in_quotes
                    elif char == ',' and not in_quotes:
                        values.append(current)
                        current = ""
                    else:
                        current += char
                values.append(current)

                if len(values) > max(number_idx, techs_idx, now_name_idx):
                    try:
                        player_num = int(values[number_idx])
                        techs_count = int(values[techs_idx])
                        researching = values[now_name_idx].strip('"')

                        if player_num in science_data:
                            science_data[player_num]['techs_known'] = techs_count
                            science_data[player_num]['researching'] = researching if researching else None
                    except (ValueError, IndexError):
                        continue

    return science_data


def parse_player_diplomacy(savegame_content: str) -> Dict[int, Dict[int, Dict[str, any]]]:
    """Parse diplomatic relationships from savegame

    Each player section contains diplstate and ai sections with data about
    their relationship with every other player.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to their relationships with other players:
        {
            player_id: {
                other_player_id: {
                    'state': str,  # Current diplomatic state (War, Peace, etc.)
                    'closest': str,  # Best relationship achieved
                    'first_contact_turn': int,
                    'love': int,  # AI opinion value (-1000 to 1000)
                    'embassy': bool,
                    'shared_vision': bool
                }
            }
        }
    """
    diplomacy = {}

    # Find all player sections
    player_sections = re.finditer(r'\[player(\d+)\]', savegame_content)
    player_starts = []

    for match in player_sections:
        player_starts.append((int(match.group(1)), match.end()))

    # Process each player section
    for i, (player_id, start_pos) in enumerate(player_starts):
        # Find end of this player section
        if i + 1 < len(player_starts):
            end_pos = savegame_content.rfind('\n[player', start_pos, player_starts[i + 1][1])
            if end_pos == -1:
                end_pos = player_starts[i + 1][1] - len(f'[player{player_starts[i + 1][0]}]')
        else:
            end_pos = len(savegame_content)

        player_content = savegame_content[start_pos:end_pos]

        # Parse diplstate section
        # Format: diplstate={"col1","col2",...}\ndata_row1\ndata_row2\n...\n}
        diplstate_match = re.search(
            r'diplstate=\{([^\n]+)\n(.*?)\n\}',
            player_content,
            re.DOTALL
        )

        diplstates = []
        if diplstate_match:
            # Parse schema (first line after =)
            schema_str = diplstate_match.group(1)
            schema = [s.strip().strip('"') for s in schema_str.split(',')]

            # Parse data rows (everything between schema and closing brace)
            data_section = diplstate_match.group(2)
            for line in data_section.strip().split('\n'):
                line = line.strip()
                if not line or line == '}':
                    continue

                # Parse CSV with quoted strings
                values = []
                current = ""
                in_quotes = False
                for char in line:
                    if char == '"':
                        in_quotes = not in_quotes
                    elif char == ',' and not in_quotes:
                        values.append(current.strip().strip('"'))
                        current = ""
                    else:
                        current += char
                values.append(current.strip().strip('"'))

                if len(values) >= len(schema):
                    row = dict(zip(schema, values))
                    diplstates.append(row)

        # Parse ai section for love values
        # Format: ai={"col1","col2",...}\ndata_row1\ndata_row2\n...\n}
        ai_match = re.search(
            r'\nai=\{([^\n]+)\n(.*?)\n\}',
            player_content,
            re.DOTALL
        )

        ai_data = []
        if ai_match:
            # Parse schema
            schema_str = ai_match.group(1)
            schema = [s.strip().strip('"') for s in schema_str.split(',')]

            # Parse data rows
            data_section = ai_match.group(2)
            for line in data_section.strip().split('\n'):
                line = line.strip()
                if not line or line == '}':
                    continue

                values = [v.strip() for v in line.split(',')]
                if len(values) >= len(schema):
                    row = dict(zip(schema, values))
                    ai_data.append(row)

        # Combine diplstate and ai data
        # Each row corresponds to relationship with player 0, 1, 2, etc.
        player_relations = {}
        num_players = max(len(diplstates), len(ai_data))

        for other_id in range(num_players):
            relation = {
                'state': 'Unknown',
                'closest': 'Unknown',
                'first_contact_turn': 0,
                'love': 0,
                'embassy': False,
                'shared_vision': False
            }

            if other_id < len(diplstates):
                ds = diplstates[other_id]
                relation['state'] = ds.get('current', 'Unknown')
                relation['closest'] = ds.get('closest', 'Unknown')
                try:
                    relation['first_contact_turn'] = int(ds.get('first_contact_turn', 0))
                except ValueError:
                    pass
                relation['embassy'] = ds.get('embassy', 'FALSE').upper() == 'TRUE'
                relation['shared_vision'] = ds.get('gives_shared_vision', 'FALSE').upper() == 'TRUE'

            if other_id < len(ai_data):
                try:
                    relation['love'] = int(ai_data[other_id].get('love', 0))
                except ValueError:
                    pass

            player_relations[other_id] = relation

        diplomacy[player_id] = player_relations

    return diplomacy


def parse_player_technologies(savegame_content: str, ruleset_techs: Optional[Dict] = None) -> Dict[int, set]:
    """Parse detailed technology discoveries from savegame

    Args:
        savegame_content: Decompressed savegame file content
        ruleset_techs: Optional dict mapping tech_id to tech data from ruleset

    Returns:
        Dict mapping player_id to set of known tech IDs:
        {
            player_id: {tech_id1, tech_id2, ...}
        }
    """
    player_techs = {}

    # Find research section
    research_match = re.search(r'\[research\](.*?)\ncount=', savegame_content, re.DOTALL)
    if not research_match:
        return player_techs

    research_content = research_match.group(1)

    # Find research schema - note: it doesn't have closing }, just ends with newline
    schema_match = re.search(r'r=\{(.+)\n', research_content)
    if not schema_match:
        return player_techs

    schema = schema_match.group(1).replace('"', '').split(',')

    try:
        number_idx = schema.index('number')
        done_idx = schema.index('done')
    except ValueError:
        return player_techs

    # Find research data lines - they start with a number
    # Format: number,"goal_name",techs,futuretech,bulbs_before,"saved_name",bulbs,"now_name",free_bulbs,"done_binary_string"
    research_lines = re.findall(r'^(\d+,.+)$', research_content, re.MULTILINE)

    for line in research_lines:
        # Parse CSV carefully, handling quoted strings
        values = []
        current = ""
        in_quotes = False
        for char in line:
            if char == '"':
                in_quotes = not in_quotes
            elif char == ',' and not in_quotes:
                values.append(current)
                current = ""
            else:
                current += char
        values.append(current)

        if len(values) <= max(number_idx, done_idx):
            continue

        try:
            player_id = int(values[number_idx])
            done_string = values[done_idx].strip('"')

            # Parse binary string - each '1' means tech is known
            # Tech IDs start at 0
            known_techs = set()
            for tech_id, bit in enumerate(done_string):
                if bit == '1':
                    known_techs.add(str(tech_id))

            player_techs[player_id] = known_techs

        except (ValueError, IndexError):
            continue

    return player_techs


def parse_player_gold(savegame_content: str) -> Dict[int, int]:
    """Parse player gold/treasury from savegame.

    Gold is stored in each player section as 'gold=N' after ai.level and ai.barb_type.
    This extracts the gold value for each player, enabling baseline comparison
    without needing to replay the game.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to gold amount:
        {0: 1409, 1: 425, 2: 1290, ...}
    """
    player_gold = {}

    # Find all player sections
    player_sections = re.finditer(r'\[player(\d+)\]', savegame_content)
    player_starts = []

    for match in player_sections:
        player_starts.append((int(match.group(1)), match.end()))

    # Process each player section
    for i, (player_id, start_pos) in enumerate(player_starts):
        # Find end of this player section
        if i + 1 < len(player_starts):
            end_pos = player_starts[i + 1][1] - len(f'[player{player_starts[i + 1][0]}]')
        else:
            # Find next section marker
            next_section = savegame_content.find('\n[', start_pos)
            end_pos = next_section if next_section != -1 else len(savegame_content)

        player_content = savegame_content[start_pos:end_pos]

        # Extract gold value
        gold_match = re.search(r'\ngold=(\d+)', player_content)
        if gold_match:
            player_gold[player_id] = int(gold_match.group(1))

    return player_gold


def parse_player_scores(savegame_content: str) -> Dict[int, Dict[str, int]]:
    """Parse player score data from savegame [scoreN] sections.

    Score sections contain comprehensive metrics for each player including
    population, cities, techs, wonders, etc. This enables baseline comparison
    without needing to replay the game.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to score metrics:
        {
            0: {
                'happy': 9, 'content': 25, 'unhappy': 9,
                'techs': 22, 'population': 1480, 'cities': 16,
                'units': 3, 'wonders': 0, 'landarea': 166000, ...
            },
            ...
        }
    """
    player_scores = {}

    # Find all [scoreN] sections
    score_sections = re.finditer(r'\[score(\d+)\](.*?)(?=\[score\d+\]|\[|\Z)', savegame_content, re.DOTALL)

    for match in score_sections:
        player_id = int(match.group(1))
        section_content = match.group(2)

        scores = {}
        # Parse key=value pairs
        for line in section_content.strip().split('\n'):
            line = line.strip()
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                # Try to parse as int
                try:
                    scores[key] = int(value)
                except ValueError:
                    scores[key] = value

        if scores:
            player_scores[player_id] = scores

    return player_scores


def parse_tile_ownership(savegame_content: str) -> Dict[int, int]:
    """Parse tile ownership from map section and count tiles per player.

    The [map] section contains owner rows like:
        owner0000="-,-,-,0,0,1,1,-,-"
    where '-' means unowned and digits are player IDs.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to owned tile count:
        {0: 225, 1: 275, 2: 180, ...}
    """
    tile_counts: Dict[int, int] = {}

    # Find all owner rows: ownerNNNN="values"
    for match in re.finditer(r'^owner\d+=("?)(.+?)\1\s*$', savegame_content, re.MULTILINE):
        row_data = match.group(2)
        for cell in row_data.split(','):
            cell = cell.strip()
            if cell and cell != '-':
                try:
                    pid = int(cell)
                    tile_counts[pid] = tile_counts.get(pid, 0) + 1
                except ValueError:
                    continue

    return tile_counts



# ---------------------------------------------------------------------------
# Omniscient per-player state (cities / units / alive / government)
#
# The recorder is a FreeCiv client attached to player 0, so every per-player
# metric derived from client state files is fog-of-war limited for players
# 1..N (cities/units the observer never saw are simply absent). The savegame
# is the server's complete view; the parsers below read it so the serializer
# can override the client-view metrics with ground truth.
# ---------------------------------------------------------------------------

def _split_csv_row(line: str) -> List[str]:
    """Split one savegame table row on commas, honouring double quotes.

    Quoted fields are returned without their quotes; ``"a,b"`` stays one field.
    """
    values: List[str] = []
    current: List[str] = []
    in_quotes = False
    for char in line:
        if char == '"':
            in_quotes = not in_quotes
        elif char == ',' and not in_quotes:
            values.append(''.join(current))
            current = []
        else:
            current.append(char)
    values.append(''.join(current))
    return values


def _iter_player_sections(savegame_content: str):
    """Yield (player_id, section_text) for every ``[playerN]`` section.

    A section runs from its header to the next ``[...]`` section header at the
    start of a line (normally the matching ``[scoreN]``).
    """
    headers = list(re.finditer(r'^\[player(\d+)\]', savegame_content, re.MULTILINE))
    for i, match in enumerate(headers):
        start = match.end()
        nxt = re.compile(r'^\[', re.MULTILINE).search(savegame_content, start)
        end = nxt.start() if nxt else len(savegame_content)
        yield int(match.group(1)), savegame_content[start:end]


def _section_scalar(section: str, key: str) -> Optional[str]:
    """Return the raw value of ``key=value`` in a section (quotes stripped)."""
    match = re.search(r'^' + re.escape(key) + r'=(.*)$', section, re.MULTILINE)
    if not match:
        return None
    return match.group(1).strip().strip('"')


def _parse_table(section: str, table_name: str) -> List[Dict[str, str]]:
    """Parse a freeciv savegame table ``name={"col",...\nrow\nrow\n}``.

    Returns one dict per row keyed by column name. Missing tables (e.g. the
    ``c=`` table of a player with ncities=0) yield an empty list.
    """
    header_match = re.search(r'^' + re.escape(table_name) + r'=\{(.*)$', section, re.MULTILINE)
    if not header_match:
        return []
    columns = _split_csv_row(header_match.group(1).rstrip('}'))
    rows: List[Dict[str, str]] = []
    pos = header_match.end()
    while True:
        nl = section.find('\n', pos)
        if nl == -1:
            break
        line = section[pos:nl]
        pos = nl + 1
        if line.startswith('}'):
            break
        if not line.strip():
            continue
        values = _split_csv_row(line)
        if len(values) < len(columns):
            # Defensive: a wrapped/odd row; keep what we can align.
            values += [''] * (len(columns) - len(values))
        rows.append(dict(zip(columns, values)))
    return rows


def _to_int(value: Optional[str], default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def parse_player_cities(savegame_content: str) -> Dict[int, List[Dict[str, object]]]:
    """Parse every player's city table from the savegame.

    Returns ``{player_id: [{'name', 'size', 'x', 'y', 'id', 'improvements'}]}``.
    Players present in the savegame but without cities map to ``[]``.
    ``improvements`` is the raw 0/1 string indexed like ``[savefile]
    improvement_vector``.
    """
    cities: Dict[int, List[Dict[str, object]]] = {}
    for pid, section in _iter_player_sections(savegame_content):
        rows = _parse_table(section, 'c')
        cities[pid] = [{
            'name': row.get('name', ''),
            'size': _to_int(row.get('size')),
            'x': _to_int(row.get('x')),
            'y': _to_int(row.get('y')),
            'id': _to_int(row.get('id')),
            'improvements': row.get('improvements', ''),
        } for row in rows]
    return cities


def parse_player_units(savegame_content: str) -> Dict[int, List[Dict[str, object]]]:
    """Parse every player's unit table from the savegame.

    Returns ``{player_id: [{'id', 'type', 'x', 'y', 'hp', 'veteran',
    'homecity'}]}``; ``type`` is the ruleset unit type name
    (``type_by_name``). Players without units map to ``[]``.

    NOTE: the savegame carries no attack strengths and the recording's
    ruleset.json has no unit types, so the military split is done by unit
    type name against a per-ruleset table (``ZERO_ATTACK_UNIT_TYPES``); see
    ``military_unit_count``.
    """
    units: Dict[int, List[Dict[str, object]]] = {}
    for pid, section in _iter_player_sections(savegame_content):
        rows = _parse_table(section, 'u')
        units[pid] = [{
            'id': _to_int(row.get('id')),
            'type': row.get('type_by_name', ''),
            'x': _to_int(row.get('x')),
            'y': _to_int(row.get('y')),
            'hp': _to_int(row.get('hp')),
            'veteran': _to_int(row.get('veteran')),
            'homecity': _to_int(row.get('homecity')),
        } for row in rows]
    return units


# Unit types the classic/civ2civ3 rulesets flag "NonMil" (freeciv's
# is_military_unit() is the negation; [scoreN].units counts the rest).
CIVILIAN_UNIT_TYPES = frozenset({
    'Settlers', 'Migrants', 'Workers', 'Engineers', 'Explorer', 'Caravan',
    'Freight', 'Diplomat', 'Spy', 'Leader', 'Barbarian Leader',
})

# Unit types with attack_strength == 0 in the classic/civ2civ3 rulesets: the
# NonMil types plus the pure transports. The client-side metric
# (``military_units_count`` = units with ``type_attack_strength > 0``) excludes
# these, whereas freeciv's [scoreN].units still counts Galleon/Transport/AWACS
# as military (verified on rng5001: player 0 T155 client 27 vs score.units 28,
# the difference being one Galleon).
ZERO_ATTACK_UNIT_TYPES = CIVILIAN_UNIT_TYPES | frozenset({'Galleon', 'Transport', 'AWACS'})

# Rulesets whose unit-type names the table above is known to cover.
MILITARY_TYPE_RULESETS = frozenset({'classic', 'civ2civ3'})


def parse_rulesetdir(savegame_content: str) -> str:
    """Return ``[game] rulesetdir`` (e.g. ``"classic"``), or ``''``."""
    match = re.search(r'^rulesetdir="?([^"\n]*)"?$', savegame_content, re.MULTILINE)
    return match.group(1).strip() if match else ''


def count_military_units_by_type(unit_list: List[Dict[str, object]]) -> int:
    """Count units whose type has attack strength > 0 (client definition)."""
    return sum(1 for u in unit_list if (u.get('type') or '') not in ZERO_ATTACK_UNIT_TYPES)


def military_unit_count(unit_list: List[Dict[str, object]],
                        score_row: Optional[Dict[str, int]],
                        is_barbarian: bool,
                        rulesetdir: str) -> int:
    """Military unit count for one player, matching the client metric.

    Definition used (documented for the serializer):
      * rulesetdir in ``MILITARY_TYPE_RULESETS``: count units from the unit
        table whose type is not in ``ZERO_ATTACK_UNIT_TYPES`` -- identical to
        the client's ``type_attack_strength > 0`` (exact for player 0 on
        rng5001 across all 152 turns).
      * otherwise: ``[scoreN].units`` for scored players (freeciv score.c's
        is_military_unit count, which additionally counts zero-attack
        transports), falling back to the type table for unscored
        (barbarian) players whose [scoreN] rows are all zero.
    """
    if rulesetdir in MILITARY_TYPE_RULESETS:
        return count_military_units_by_type(unit_list)
    score_units = (score_row or {}).get('units')
    if not is_barbarian and isinstance(score_units, int):
        return score_units
    return count_military_units_by_type(unit_list)


def parse_player_alive(savegame_content: str) -> Dict[int, bool]:
    """Parse ``is_alive`` for every ``[playerN]`` section."""
    alive: Dict[int, bool] = {}
    for pid, section in _iter_player_sections(savegame_content):
        raw = _section_scalar(section, 'is_alive')
        alive[pid] = (raw or '').upper() == 'TRUE'
    return alive


def parse_player_governments(savegame_content: str) -> Dict[int, str]:
    """Parse ``government_name`` for every ``[playerN]`` section."""
    governments: Dict[int, str] = {}
    for pid, section in _iter_player_sections(savegame_content):
        governments[pid] = _section_scalar(section, 'government_name') or ''
    return governments


def parse_player_barbarian_types(savegame_content: str) -> Dict[int, str]:
    """Parse ``ai.barb_type`` per player ("None" for regular civilisations).

    Barbarian/pirate players are never scored by the server (all ``[scoreN]``
    fields stay 0), so callers must not cross-check their city counts
    against ``score.cities``.
    """
    barb: Dict[int, str] = {}
    for pid, section in _iter_player_sections(savegame_content):
        barb[pid] = _section_scalar(section, 'ai.barb_type') or 'None'
    return barb


def parse_player_declared_counts(savegame_content: str) -> Dict[int, Dict[str, int]]:
    """Parse the ``ncities`` / ``nunits`` scalars declared in each player section."""
    counts: Dict[int, Dict[str, int]] = {}
    for pid, section in _iter_player_sections(savegame_content):
        counts[pid] = {
            'ncities': _to_int(_section_scalar(section, 'ncities')),
            'nunits': _to_int(_section_scalar(section, 'nunits')),
        }
    return counts


def parse_improvement_vector(savegame_content: str) -> List[str]:
    """Parse ``[savefile] improvement_vector`` (name per improvements-bit index)."""
    match = re.search(r'^improvement_vector=(.*?)(?=^\w+=|^\[)', savegame_content,
                      re.MULTILINE | re.DOTALL)
    if not match:
        return []
    return [v for v in _split_csv_row(match.group(1).replace('\n', '')) if v]


def count_wonders_from_savegame(cities: Dict[int, List[Dict[str, object]]],
                                improvement_vector: List[str],
                                ruleset: Optional[Dict]) -> Optional[Dict[int, int]]:
    """Count wonders (great + small, matching the client-side definition) per
    player from the savegame city tables.

    Requires the ruleset's ``improvements`` (for genus) and the savefile's
    ``improvement_vector`` (bit index -> improvement name). Returns None when
    either is unavailable so the caller can keep the client-view value.
    """
    if not improvement_vector or not ruleset or 'improvements' not in ruleset:
        return None
    wonder_names = set()
    for impr in ruleset['improvements'].values():
        genus = impr.get('genus', 2)
        soundtag = impr.get('soundtag', '') or ''
        if genus in (0, 1) or soundtag.startswith('w'):
            wonder_names.add(impr.get('name'))
    if not wonder_names:
        return None
    wonder_bits = [i for i, name in enumerate(improvement_vector) if name in wonder_names]
    result: Dict[int, int] = {}
    for pid, city_list in cities.items():
        count = 0
        for city in city_list:
            bits = city.get('improvements', '') or ''
            count += sum(1 for i in wonder_bits if i < len(bits) and bits[i] == '1')
        result[pid] = count
    return result


def parse_player_states_for_conditional(savegame_content: str) -> Dict[int, dict]:
    """Parse player states in the format expected by conditional fork evaluation.

    This is a convenience function that combines gold and score parsing into
    the same format returned by ForkResult.player_states, enabling direct
    comparison between savegame baseline and fork intervention results.

    OPTIMIZATION: This function enables skipping the control fork entirely.
    Instead of running a fork to get baseline values, we parse them directly
    from the existing savegame. This cuts fork execution time in half.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to player state (matching ForkResult.player_states format):
        {
            0: {
                'name': 'S100',
                'nation': 'Egyptian',
                'gold': 1409,
                'is_alive': True,
                'researching': 'Astronomy',
                'techs': 22,
                'cities': 16,
                'population': 1480,  # Freeciv population metric (NOT citizen count)
                'citizen_population': 42,  # Sum of citizen types (matches game-state)
                'total_score': 87,  # Actual Freeciv score from score section
                'tile_count': 246,  # Owned tiles from map (matches game-state territory)
                ...
            },
            ...
        }
    """
    player_states = {}

    # Get gold for each player
    gold_data = parse_player_gold(savegame_content)

    # Get score metrics for each player
    score_data = parse_player_scores(savegame_content)

    # Get nation names
    nation_data = parse_player_nations(savegame_content)

    # Get science/research data
    science_data = parse_player_science(savegame_content)

    # Get tile ownership counts from map
    tile_ownership = parse_tile_ownership(savegame_content)

    # Find player names and alive status from player sections
    player_sections = re.finditer(r'\[player(\d+)\](.*?)(?=\[player\d+\]|\[game\]|\Z)', savegame_content, re.DOTALL)

    for match in player_sections:
        player_id = int(match.group(1))
        player_content = match.group(2)

        # Extract name
        name_match = re.search(r'\nname="([^"]+)"', player_content)
        name = name_match.group(1) if name_match else f"Player {player_id}"

        # Extract is_alive
        alive_match = re.search(r'\nis_alive=(TRUE|FALSE)', player_content)
        is_alive = alive_match.group(1) == 'TRUE' if alive_match else True

        scores = score_data.get(player_id, {})

        # Citizen population = sum of citizen types (matches game-state aggregate_city_metric('size'))
        citizen_pop = (
            scores.get('happy', 0) + scores.get('content', 0) +
            scores.get('unhappy', 0) + scores.get('angry', 0) +
            scores.get('specialists0', 0) + scores.get('specialists1', 0) +
            scores.get('specialists2', 0)
        )

        player_states[player_id] = {
            'name': name,
            'nation': nation_data.get(player_id, f"Nation {player_id}"),
            'gold': gold_data.get(player_id, 0),
            'is_alive': is_alive,
            'researching': science_data.get(player_id, {}).get('researching'),
            # From score section
            'techs': scores.get('techs', 0),
            'cities': scores.get('cities', 0),
            'population': scores.get('population', 0),  # Freeciv metric (NOT citizen count)
            'units': scores.get('units', 0),
            'wonders': scores.get('wonders', 0),
            'landarea': scores.get('landarea', 0),
            # Corrected fields for continuous conditional questions
            'citizen_population': citizen_pop,  # Sum of citizen types = game-state population
            'total_score': scores.get('total', 0),  # Actual Freeciv score
            'tile_count': tile_ownership.get(player_id, 0),  # Owned tiles = game-state territory
        }

    return player_states


def parse_city_wonders(savegame_content: str) -> Dict[int, Dict[str, any]]:
    """Parse city improvement data from savegame to track wonders

    Each city has an improvements binary string where each position indicates
    if that improvement is built. Position corresponds to improvement ID.

    Args:
        savegame_content: Decompressed savegame file content

    Returns:
        Dict mapping player_id to their wonders/improvements data:
        {
            player_id: {
                'cities': {
                    city_id: {
                        'name': str,
                        'improvements': str (binary string)
                    }
                },
                'improvements_built': set of improvement IDs built by this player
            }
        }
    """
    player_data = {}

    # Find all player sections and their cities
    player_sections = re.finditer(r'\[player(\d+)\]', savegame_content)
    player_starts = []

    for match in player_sections:
        player_starts.append((int(match.group(1)), match.start(), match.end()))

    # Process each player section
    for i, (player_id, _, content_start) in enumerate(player_starts):
        # Find end of this player section
        if i + 1 < len(player_starts):
            section_end = player_starts[i + 1][1]
        else:
            section_end = len(savegame_content)

        player_content = savegame_content[content_start:section_end]

        # Find city schema
        schema_match = re.search(r'c=\{([^}]+)\}', player_content)
        if not schema_match:
            continue

        schema = schema_match.group(1).replace('"', '').split(',')

        # Find indices for city data
        try:
            id_idx = schema.index('id')
            name_idx = schema.index('name')
            improvements_idx = schema.index('improvements')
        except ValueError:
            continue

        # Initialize player data
        player_data[player_id] = {
            'cities': {},
            'improvements_built': set()
        }

        # Find city data lines (start after schema definition)
        schema_end = schema_match.end()
        # Cities are in lines that start with coordinates (y,x,...)
        city_lines = re.findall(r'\n(\d+,\d+,\d+,[^\n]+)', player_content[schema_end - content_start:])

        for city_line in city_lines:
            # Parse CSV carefully, handling quoted strings
            values = []
            current = ""
            in_quotes = False
            for char in city_line:
                if char == '"':
                    in_quotes = not in_quotes
                elif char == ',' and not in_quotes:
                    values.append(current)
                    current = ""
                else:
                    current += char
            values.append(current)

            if len(values) <= max(id_idx, name_idx, improvements_idx):
                continue

            try:
                city_id = int(values[id_idx])
                city_name = values[name_idx].strip('"')
                improvements_str = values[improvements_idx].strip('"')

                player_data[player_id]['cities'][city_id] = {
                    'name': city_name,
                    'improvements': improvements_str
                }

                # Track which improvements are built (positions with '1')
                for impr_id, bit in enumerate(improvements_str):
                    if bit == '1':
                        player_data[player_id]['improvements_built'].add(impr_id)

            except (ValueError, IndexError):
                continue

    return player_data


def extract_complete_data_from_savegame(username: str, turn: int, host: str = 'localhost', port: int = 8080, recording_dir: Optional[str] = None) -> Optional[Dict[str, any]]:
    """Extract complete game data from savegame file

    Reads savegames from the local recordings directory. Savegames should be
    downloaded during the game recording phase (see run_world.py).

    Args:
        username: Player username
        turn: Turn number (will try turn and turn+1, as final save may be labeled as next turn)
        host: Server host (unused, kept for backward compatibility)
        port: Server port (unused, kept for backward compatibility)
        recording_dir: Path to recordings directory containing savegames/

    Returns:
        Dict with keys 'production', 'science', and 'nations' if successful, None otherwise:
        {
            'production': {player_id: {'food': float, 'shields': float, 'trade': float}},
            'science': {player_id: {'science_per_turn': int, 'techs_known': int, 'researching': str}},
            'nations': {player_id: nation_name_or_id}
        }
    """
    if not recording_dir:
        return None

    # Find savegame in local recordings directory
    savegame_name = find_local_savegame_for_turn(username, turn, recording_dir)
    if not savegame_name:
        note_savegame_status(recording_dir, turn, 'missing')
        return None

    # Load from local directory
    result = load_local_savegame(savegame_name, recording_dir)
    if not result:
        note_savegame_status(recording_dir, turn, 'missing')
        return None

    savegame_bytes, actual_filename = result

    try:
        # Decompress
        content = decompress_savegame_content(savegame_bytes, actual_filename)

        # Parse all data
        production = parse_city_production(content)
        science = parse_player_science(content)
        nations = parse_player_nations(content)
        technologies = parse_player_technologies(content)
        diplomacy = parse_player_diplomacy(content)
        city_wonders = parse_city_wonders(content)

        # Parse gold and scores for conditional evaluation
        gold = parse_player_gold(content)
        scores = parse_player_scores(content)
        player_states = parse_player_states_for_conditional(content)

        # Omniscient per-player state (overrides the fog-of-war client view)
        cities = parse_player_cities(content)
        units = parse_player_units(content)
        alive = parse_player_alive(content)
        governments = parse_player_governments(content)
        barbarian = parse_player_barbarian_types(content)
        declared_counts = parse_player_declared_counts(content)
        tile_ownership = parse_tile_ownership(content)
        improvement_vector = parse_improvement_vector(content)
        rulesetdir = parse_rulesetdir(content)

        note_savegame_status(recording_dir, turn, 'parsed')
        return {
            'production': production,
            'science': science,
            'nations': nations,
            'technologies': technologies,
            'diplomacy': diplomacy,
            'city_wonders': city_wonders,
            'gold': gold,
            'scores': scores,
            'player_states': player_states,  # For conditional fork comparison
            'cities': cities,                # {pid: [{name,size,x,y,id,improvements}]}
            'units': units,                  # {pid: [{id,type,x,y,hp,veteran,homecity}]}
            'alive': alive,                  # {pid: bool}
            'governments': governments,      # {pid: government_name}
            'barbarian': barbarian,          # {pid: ai.barb_type} ("None" = real civ)
            'declared_counts': declared_counts,  # {pid: {ncities, nunits}}
            'tile_ownership': tile_ownership,    # {pid: owned tile count}
            'improvement_vector': improvement_vector,  # bit index -> improvement name
            'rulesetdir': rulesetdir,            # e.g. "classic" (military type table)
        }

    except Exception as e:
        # NEVER swallow this silently: a failed parse means serialization
        # degrades to the embassy-gated player view (frozen civs, no wonders,
        # empty diplomacy). Log loudly and record the failure so the
        # savegame_coverage stamp (and FBSIM_REQUIRE_SAVEGAME_COVERAGE) see it.
        note_savegame_status(recording_dir, turn, 'failed')
        logger.error(
            f"Savegame parse FAILED for turn {turn} ({actual_filename}): {e!r}. "
            f"Extraction will degrade to the embassy-gated player view for this turn.",
            exc_info=True)
        print(f"ERROR: savegame parse failed for turn {turn} ({actual_filename}): {e!r}")
        return None


# Keep old function for backward compatibility
def extract_username_from_config(config) -> str:
    """Extract username from report config

    Args:
        config: ReportConfig instance with recording_dir attribute

    Resolution order:
      1. an explicit ``savegame_username`` (or ``username``) attribute on
         the config (e.g. a corpus dir like .../forks/rng5001 whose savegames
         are named seed1000forkrng5001_T60_*.sav.zst)
      2. the path component after ``recordings`` in ``recording_dir``
      3. the common ``<username>_T<turn>_`` prefix of the files actually
         present in ``<recording_dir>/savegames``
      4. the legacy default ``'myagent2'``

    Returns:
        Username string (defaults to 'myagent2' if not found)
    """
    for attr in ('savegame_username', 'username'):
        explicit = getattr(config, attr, None)
        if isinstance(explicit, str) and explicit:
            return explicit

    username = 'myagent2'  # default
    recording_dir = getattr(config, 'recording_dir', None)
    if recording_dir:
        parts = str(recording_dir).rstrip('/').split('/')
        if 'recordings' in parts:
            idx = parts.index('recordings')
            if idx + 1 < len(parts):
                return parts[idx + 1]
        # Infer from the savegame filenames themselves
        savegames_dir = Path(recording_dir) / 'savegames'
        if savegames_dir.is_dir():
            prefixes = set()
            for path in savegames_dir.iterdir():
                match = re.match(r'^(.+?)_T\d+_', path.name)
                if match:
                    prefixes.add(match.group(1))
            if len(prefixes) == 1:
                return prefixes.pop()
    return username


def get_savegame_data_for_report(config, turn: int) -> Optional[Dict[str, any]]:
    """Get complete savegame data for a specific turn in a report

    This is a convenience wrapper that extracts the username from config
    and retrieves savegame data for the specified turn. Automatically
    persists savegames to the recordings directory.

    Args:
        config: ReportConfig instance with recording_dir attribute
        turn: Turn number to get data for

    Returns:
        Dict with 'production' and 'science' keys if successful, None otherwise
    """
    username = extract_username_from_config(config)
    recording_dir = getattr(config, 'recording_dir', None)
    return extract_complete_data_from_savegame(username, turn, recording_dir=recording_dir)
