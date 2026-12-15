import glob
import os
import re
import tempfile
import time
import urllib.request
from copy import copy
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import urljoin

from filelock import FileLock

from freeciv_world.configs import fc_args, fc_web_args

TEMP_DIR = tempfile.gettempdir()


class PortStatus:
    """
    A class used to represent the status of ports.

    Attributes
    ----------
    status_parser : PortStatusParser
        An instance of PortStatusParser used to parse the status of ports.
    dev_ports : list
        A list of development ports.
    lock_file : str
        The path to the lock file.
    occupied_ports_file : str
        The path to the occupied ports file

    """

    def __init__(
        self,
        host_url=f"http://{fc_args['host']}:{fc_web_args['port']}",
        status_url="pubstatus",
        dev_ports=[fc_web_args['client_port']],
        lock_file=os.path.join(TEMP_DIR, "freeciv_world.lock"),
    ):
        self.status_parser = PortStatusParser(host_url, status_url)
        self.status_parser.update()
        self.service_birth = self.status_parser.data[fc_web_args['client_port']]["first_birth"]
        self.dev_ports = dev_ports
        self.lock_file = lock_file+f"_{fc_args['host']}_{fc_web_args['port']}"
        self.occupied_ports_file = os.path.join(
            TEMP_DIR, f"civrealm_occupied_ports_{fc_args['host']}_{fc_web_args['port']}_{self.service_birth}.txt"
        )
        self._cache = {}

        with FileLock(self.lock_file, mode=0o666):
            if os.path.exists(self.occupied_ports_file):
                return

            # Remove occupied_ports_file if docker restarted
            for file in glob.glob(os.path.join(TEMP_DIR, f"civrealm_occupied_ports_{fc_args['host']}_{fc_web_args['port']}_*.txt")):
                os.remove(file)
            # Create the occupied_ports_file
            with open(self.occupied_ports_file, "w", encoding="utf-8") as _:
                pass  # Do nothing, just create an empty file

            os.chmod(self.occupied_ports_file,mode=0o666)

    def __iter__(self):
        return self

    def __next__(self):
        return self.get()

    @property
    def status(self) -> dict:
        """
        the current status of all ports.
        """
        self.status_parser.update()
        data = self.status_parser.data
        if self._cache != {}:
            for port, subdict in data.items():
                # if (
                #     abs(subdict["birth"] - self._cache.get(port, {"birth": 0})["birth"])
                #     < 3
                # ):
                if (
                    subdict["restart"]
                    == self._cache.get(port, {"restart": -1})["restart"]
                ):
                    subdict["user"] = max(
                        self._cache[port]["user"], subdict["user"])
        self._cache = copy(data)

        return data

    @property
    def nondev_status(self) -> dict:
        """
        the current status of all non-development ports.
        """
        return {
            port: val
            for port, val in self.status.items()
            if (port not in self.dev_ports)
        }

    @property
    def single(self):
        """
        the current status of all singleplayer ports.
        """
        return {
            port: val
            for port, val in self.nondev_status.items()
            if (val.get("type", None) == "singleplayer")
        }

    @property
    def multi(self):
        """
        the current status of all multiplayer ports.
        """
        return {
            port: val
            for port, val in self.nondev_status.items()
            if (val.get("type", None) == "multiplayer")
        }

    @property
    def _idles(self):
        return [
            port
            for port, val in self.nondev_status.items()
            if (
                (val.get("type", None) == "multiplayer")
                and (val["user"] == 0)
                and (val["status"] == "OK")
                and (val["uptime"] > 20)
            )
        ]

    @property
    def empties(self):
        """
        the current status of all empty multiplayer ports.
        """
        with FileLock(self.lock_file,mode=0o666):
            with open(self.occupied_ports_file, "r", encoding="utf-8") as file:
                lines = file.readlines()
                occupied_ports = [int(line.strip().split()[0])
                                  for line in lines]
        return [port for port in self._idles if port not in occupied_ports]

    @staticmethod
    def _parse_claim_line(line):
        """Parse an occupied-ports row: `port uptime restart user [username]`.

        The 5th (username) column tags who claimed the port so a fork lane can
        release its own stale claims without touching other lanes' claims.
        Rows written by older code lack the column; they parse as username '-'.
        """
        tokens = line.strip().split()
        if len(tokens) < 4:
            return None
        row = [int(tokens[0]), int(tokens[1]), int(tokens[2]), int(tokens[3])]
        row.append(tokens[4] if len(tokens) > 4 else "-")
        return row

    @staticmethod
    def _format_claim_line(row):
        p, uptime, restart, user = row[0], row[1], row[2], row[3]
        username = row[4] if len(row) > 4 else "-"
        return f"{int(p)} {int(uptime)} {int(restart)} {int(user)} {username}\n"

    def _check_release(self, occupied_ports):
        # delete from occupied if port restart times is updated.
        status = self.status
        for id, row in enumerate(occupied_ports):
            port, restart, user = row[0], row[2], row[3]
            if port not in status:
                continue
            if user != status[port]["user"] and restart == status[port]["restart"]:
                occupied_ports[id][3] = max(user, status[port]["user"])

        occupied_ports = list(
            filter(
                # delete ports that has been restarted
                lambda x: status.get(int(x[0]), {"restart": x[2]})[
                    "restart"] == x[2],
                occupied_ports,
            )
        )
        # delete from occupied if port stay for idle more than 30s.
        occupied_ports = list(
            filter(
                lambda x: not (
                    ((status.get(int(x[0]), {"uptime": 0})[
                     "uptime"] - x[1]) > 30)
                    and x[3] == 0
                ),
                occupied_ports,
            )
        )
        return occupied_ports

    def get(self, port=None, username=None):
        """
        get the specified port or the next empty port (port=None) in a thread-safe way.

        The claim row is tagged with `username` (default: fc_args['username'])
        so stale claims can later be released per-username via
        release_user_claims() without disturbing concurrent claimants.
        """
        if username is None:
            username = fc_args.get('username', '-')
        username = str(username).split()[0] if str(username).strip() else '-'

        with FileLock(self.lock_file,mode=0o666):
            with open(self.occupied_ports_file, "r", encoding="utf-8") as file:
                lines = file.readlines()
                ports_data = [row for row in (
                    self._parse_claim_line(line) for line in lines)
                    if row is not None]

            empties = []
            while True:
                time.sleep(0.05)
                ports_data = self._check_release(ports_data)
                occupied_ports = [int(data[0]) for data in ports_data]
                empties = [p for p in sorted(
                    self._idles) if p not in occupied_ports]
                if port is not None and port in empties:
                    result = port
                    break
                if port is None and len(empties) > 0:
                    # choose the port with minimal restart number
                    status = self.status
                    result = min(
                        empties, key=lambda port: status[port]["restart"])
                    time.sleep(0.05)
                    break

            status = self.status
            ports_data.append(
                [result, status[result]["uptime"],
                 status[result]["restart"], 0, username]
            )
            occupied_ports_lines = [
                self._format_claim_line(row) for row in ports_data
            ]
            with open(self.occupied_ports_file, "w", encoding="utf-8") as file:
                file.writelines(occupied_ports_lines)
        return result

    def release_user_claims(self, username):
        """Release the port claims held by `username` only.

        This replaces the old destructive pattern of calling clear() before
        every fork, which wiped EVERY concurrent lane's claims (and the lock
        file) and caused port collisions at high concurrency. Claims tagged
        with other usernames (or untagged legacy rows) are left untouched.
        """
        username = str(username).split()[0] if str(username).strip() else '-'
        if not os.path.exists(self.occupied_ports_file):
            return 0
        with FileLock(self.lock_file, mode=0o666):
            with open(self.occupied_ports_file, "r", encoding="utf-8") as file:
                lines = file.readlines()
            rows = [row for row in (
                self._parse_claim_line(line) for line in lines)
                if row is not None]
            kept = [row for row in rows if row[4] != username]
            released = len(rows) - len(kept)
            if released:
                with open(self.occupied_ports_file, "w", encoding="utf-8") as file:
                    file.writelines(self._format_claim_line(row) for row in kept)
        return released

    def clear(self):
        """
        delete lock file and occupied ports file

        WARNING: destructive across ALL concurrent users of this host — it
        wipes every lane's port claims. Prefer release_user_claims().
        """
        with open(self.occupied_ports_file, "w", encoding="utf-8") as _:
            pass  # Do nothing, just create an empty file
        os.chmod(self.occupied_ports_file, mode=0o666)
        if os.path.exists(self.lock_file):
            os.remove(self.lock_file)


class PortStatusParser(HTMLParser):
    def __init__(self, host_url, status_url):
        super().__init__()
        self.host_url = host_url
        self.status_purl = status_url
        self.data = {}
        self.current_port = None
        self.current_link = ""
        self.within_tag = []
        self.after_date = False
        self.port_parser = re.compile(
            r".*Process status: (?P<status>[a-zA-Z]+).*Process Uptime: (?P<uptime>\d+).*count (?P<user>\d+).*"
        )

    def update(self, timeout_s=300):
        """Read the status page until it lists our client port (publite2 starts the servers gradually)."""
        deadline = time.monotonic() + timeout_s
        last = "not listed"
        while True:
            self.data = {}
            try:  # the stack may still be starting: refused connections, errors and timeouts are retried
                with urllib.request.urlopen(urljoin(self.host_url, self.status_purl), timeout=10) as response:
                    html = response.read()
                self.feed(str(html))
                if fc_web_args['client_port'] in self.data:
                    return
                last = "not listed"
            except OSError as error:  # URLError, refused connections and timeouts are OSErrors
                last = f"{type(error).__name__}: {error}"
            if time.monotonic() > deadline:
                raise TimeoutError(f"port {fc_web_args['client_port']} is not on {self.host_url}/{self.status_purl}"
                                   f" after {timeout_s:.0f} s ({last})")
            time.sleep(0.5)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            for attr in attrs:
                if attr[0] == "href":
                    assert isinstance(attr[1], str)
                    self.current_link = attr[1].split("\\'")[1]
        self.within_tag.append(tag)

    def handle_data(self, data):
        if len(self.within_tag) == 0:
            return
        if self.within_tag[-1] == "a" and data.isdigit():
            self.current_port = int(data)
        elif self.current_port and data in ["singleplayer", "multiplayer"]:
            self.data[self.current_port]["type"] = data
        if self.after_date:
            self.after_date = False
            if self.current_port:
                self.data[self.current_port]["restart"] = int(data)
        if ":" in data:
            try:
                timestamp = datetime.strptime(
                    data, "%Y-%m-%d %H:%M:%S").timestamp()
                self.data[self.current_port]["first_birth"] = int(timestamp)
                self.after_date = True
            except Exception:
                pass

    def handle_endtag(self, tag):
        if tag == "a":
            if self.current_port:
                try:
                    self.data[self.current_port] = self.parse_port_html(
                        self.current_link
                    )
                except Exception as e:
                    self.current_link = ""
                    self.current_port = None
        if tag == "tr":
            self.current_link = ""
            self.current_port = None
        self.within_tag.pop()

    def parse_port_html(self, port_url):
        now = time.time()
        with urllib.request.urlopen(self.host_url + port_url, timeout=10) as response:
            html = response.read()
        result = self.port_parser.match(str(html))
        if result is None:
            return {}
        result = result.groupdict()
        result["user"] = int(result["user"])
        result["uptime"] = int(result["uptime"])
        result["birth"] = int(now - result["uptime"])
        time.sleep(0.001)
        return result

    def error(self, message):
        print(message)


class _LazyPortStatus:
    """Lazily-instantiated PortStatus singleton.

    PortStatus() polls the freeciv-web pubstatus endpoint in its constructor,
    so constructing it at import time makes `import freeciv_world.forking...`
    require a live server (breaking offline tools and unit tests). The real
    instance is created on first use instead.
    """

    _instance = None

    def _real(self):
        if _LazyPortStatus._instance is None:
            _LazyPortStatus._instance = PortStatus()
        return _LazyPortStatus._instance

    def __getattr__(self, name):
        return getattr(self._real(), name)

    def __setattr__(self, name, value):
        setattr(self._real(), name, value)

    def __iter__(self):
        return iter(self._real())

    def __next__(self):
        return next(self._real())


Ports = _LazyPortStatus()
