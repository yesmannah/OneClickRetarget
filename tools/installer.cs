// Setup program and uninstaller in one. Built by tools/make_release.py.
// Adapted from the setup program of Lissom Motion Refine, by the same author.
//
// make_release.py appends the release zip to the compiled program, followed by 16 bytes: the zip's
// length and the word OCRTGTPK. With a zip at its end the program installs; without one (the copy it
// leaves in the install folder as Uninstall.exe) it removes the installation.
//
// Installs for the current user only, so no administrator rights are needed.
//   /silent        no window; exit code 0 on success
//   /dir=FOLDER    install folder (default: %LOCALAPPDATA%\Programs\One Click Retarget)
//   /noshortcuts   no desktop or Start menu shortcut, no entry in "Installed apps"
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Drawing;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Text;
using System.Windows.Forms;
using Microsoft.Win32;

[assembly: AssemblyTitle("One Click Retarget Setup")]
[assembly: AssemblyProduct("One Click Retarget")]
[assembly: AssemblyVersion("@VERSION@.0")]
[assembly: AssemblyFileVersion("@VERSION@.0")]

// A part of a file, seen as a stream of its own.
sealed class SubStream : Stream
{
    readonly Stream b;
    readonly long start, len;
    long pos;
    public SubStream(Stream b, long start, long len) { this.b = b; this.start = start; this.len = len; }
    public override bool CanRead { get { return true; } }
    public override bool CanSeek { get { return true; } }
    public override bool CanWrite { get { return false; } }
    public override long Length { get { return len; } }
    public override long Position { get { return pos; } set { pos = value; } }
    public override void Flush() { }
    public override int Read(byte[] buffer, int offset, int count)
    {
        if (pos >= len) return 0;
        if (count > len - pos) count = (int)(len - pos);
        b.Position = start + pos;
        int n = b.Read(buffer, offset, count);
        pos += n;
        return n;
    }
    public override long Seek(long offset, SeekOrigin origin)
    {
        pos = origin == SeekOrigin.Begin ? offset : origin == SeekOrigin.Current ? pos + offset : len + offset;
        return pos;
    }
    public override void SetLength(long value) { throw new NotSupportedException(); }
    public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
}

static class Setup
{
    public const string Name = "One Click Retarget";
    public const string Exe = "OneClickRetarget.exe";
    public const string Version = "@VERSION@";
    const string Magic = "OCRTGTPK";
    const string RegKey = @"Software\Microsoft\Windows\CurrentVersion\Uninstall\OneClickRetarget";
    // everything setup puts into the install folder; the uninstaller removes these and nothing else
    static readonly string[] Folders = { "_internal", "fbx_converter" };
    static readonly string[] Files = { Exe, "README.md", "LICENSE.txt" };

    public static string Self { get { return Application.ExecutablePath; } }

    public static string DefaultDir
    {
        get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "Programs", Name); }
    }

    public static bool IsInstall(string dir)
    {
        return File.Exists(Path.Combine(dir, Exe)) && Directory.Exists(Path.Combine(dir, "_internal"));
    }

    // Where the zip starts in this file and how long it is; false when there is none.
    public static bool FindPayload(out long start, out long length)
    {
        start = length = 0;
        using (var f = new FileStream(Self, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            if (f.Length < 16) return false;
            var tail = new byte[16];
            f.Position = f.Length - 16;
            f.Read(tail, 0, 16);
            if (Encoding.ASCII.GetString(tail, 8, 8) != Magic) return false;
            length = BitConverter.ToInt64(tail, 0);
            start = f.Length - 16 - length;
            return length > 0 && start > 0;
        }
    }

    public static long PayloadSize()
    {
        long start, length, total = 0;
        if (!FindPayload(out start, out length)) return 0;
        using (var f = new FileStream(Self, FileMode.Open, FileAccess.Read, FileShare.Read))
        using (var zip = new ZipArchive(new SubStream(f, start, length), ZipArchiveMode.Read))
            foreach (var e in zip.Entries)
                total += e.Length;
        return total;
    }

    static void RemoveProgramFiles(string dir)
    {
        foreach (string d in Folders)
            if (Directory.Exists(Path.Combine(dir, d)))
                Directory.Delete(Path.Combine(dir, d), true);
        foreach (string f in Files)
            File.Delete(Path.Combine(dir, f));
    }

    static string DesktopLink { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.DesktopDirectory), Name + ".lnk"); } }
    static string MenuLink { get { return Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Programs), Name + ".lnk"); } }

    static void MakeLink(string link, string dir)
    {
        dynamic shell = Activator.CreateInstance(Type.GetTypeFromProgID("WScript.Shell"));
        dynamic s = shell.CreateShortcut(link);
        s.TargetPath = Path.Combine(dir, Exe);
        s.WorkingDirectory = dir;
        s.Description = "Retarget animations from one character to another";
        s.Save();
    }

    // report(percent) is called while the files are written.
    public static void Install(string dir, bool desktop, bool register, Action<int> report)
    {
        long start, length;
        if (!FindPayload(out start, out length))
            throw new InvalidOperationException("This setup file is incomplete. Download it again.");
        dir = Path.GetFullPath(dir);
        Directory.CreateDirectory(dir);
        if (IsInstall(dir))
            RemoveProgramFiles(dir);  // an older version
        string root = dir.TrimEnd('\\') + "\\";
        using (var f = new FileStream(Self, FileMode.Open, FileAccess.Read, FileShare.Read))
        {
            using (var zip = new ZipArchive(new SubStream(f, start, length), ZipArchiveMode.Read))
            {
                long total = 0, done = 0;
                foreach (var e in zip.Entries) total += e.Length;
                var buf = new byte[1 << 16];
                int last = -1;
                foreach (var e in zip.Entries)
                {
                    // the zip holds the program's files directly; they go into dir
                    string rel = e.FullName;
                    if (rel.Length == 0 || rel.EndsWith("/")) continue;
                    string dst = Path.GetFullPath(Path.Combine(dir, rel.Replace('/', '\\')));
                    if (!dst.StartsWith(root, StringComparison.OrdinalIgnoreCase))
                        throw new InvalidDataException("Unexpected path in the package: " + e.FullName);
                    Directory.CreateDirectory(Path.GetDirectoryName(dst));
                    using (var src = e.Open())
                    using (var o = new FileStream(dst, FileMode.Create, FileAccess.Write))
                    {
                        int n;
                        while ((n = src.Read(buf, 0, buf.Length)) > 0)
                        {
                            o.Write(buf, 0, n);
                            done += n;
                            int pct = total > 0 ? (int)(done * 100 / total) : 100;
                            if (pct != last && report != null) { last = pct; report(pct); }
                        }
                    }
                    File.SetLastWriteTime(dst, e.LastWriteTime.DateTime);
                }
                if (register)
                    WriteUninstaller(f, start, dir, total);
            }
        }
        if (register)
        {
            MakeLink(MenuLink, dir);
            if (desktop) MakeLink(DesktopLink, dir);
        }
    }

    static void WriteUninstaller(FileStream self, long programLength, string dir, long installedBytes)
    {
        string un = Path.Combine(dir, "Uninstall.exe");
        using (var o = new FileStream(un, FileMode.Create, FileAccess.Write))
        {
            var buf = new byte[1 << 16];
            self.Position = 0;
            long left = programLength;
            while (left > 0)
            {
                int n = self.Read(buf, 0, (int)Math.Min(buf.Length, left));
                if (n <= 0) break;
                o.Write(buf, 0, n);
                left -= n;
            }
        }
        using (var k = Registry.CurrentUser.CreateSubKey(RegKey))
        {
            k.SetValue("DisplayName", Name);
            k.SetValue("DisplayVersion", Version);
            k.SetValue("Publisher", "yesmannah");
            k.SetValue("InstallLocation", dir);
            k.SetValue("DisplayIcon", Path.Combine(dir, Exe));
            k.SetValue("UninstallString", "\"" + un + "\"");
            k.SetValue("QuietUninstallString", "\"" + un + "\" /silent");
            k.SetValue("EstimatedSize", (int)(installedBytes / 1024), RegistryValueKind.DWord);
            k.SetValue("NoModify", 1, RegistryValueKind.DWord);
            k.SetValue("NoRepair", 1, RegistryValueKind.DWord);
        }
    }

    public static void Uninstall()
    {
        string dir = Path.GetDirectoryName(Self);
        if (IsInstall(dir))
            RemoveProgramFiles(dir);
        File.Delete(DesktopLink);
        File.Delete(MenuLink);
        Registry.CurrentUser.DeleteSubKey(RegKey, false);
        // This file is in use until the program ends: a command line removes it a moment later,
        // and the folder too if nothing else is left in it.
        var p = new ProcessStartInfo("cmd.exe", "/c ping -n 3 127.0.0.1 >nul & del \"" + Self + "\" & rmdir \"" + dir + "\"");
        p.WindowStyle = ProcessWindowStyle.Hidden;
        p.CreateNoWindow = true;
        p.WorkingDirectory = Path.GetTempPath();
        Process.Start(p);
    }

    static string Arg(string[] args, string name)
    {
        foreach (string a in args)
            if (a.StartsWith(name + "=", StringComparison.OrdinalIgnoreCase))
                return a.Substring(name.Length + 1).Trim('"');
        return null;
    }

    static bool Flag(string[] args, string name)
    {
        return Array.Exists(args, a => string.Equals(a, name, StringComparison.OrdinalIgnoreCase));
    }

    [STAThread]
    static int Main(string[] args)
    {
        long start, length;
        bool silent = Flag(args, "/silent");
        bool install = FindPayload(out start, out length);
        try
        {
            if (!install)
            {
                if (!silent && MessageBox.Show("Remove " + Name + " from this PC?", Name, MessageBoxButtons.YesNo,
                                               MessageBoxIcon.Question) != DialogResult.Yes)
                    return 1;
                Uninstall();
                if (!silent)
                    MessageBox.Show(Name + " was removed.", Name, MessageBoxButtons.OK, MessageBoxIcon.Information);
                return 0;
            }
            if (silent)
            {
                bool register = !Flag(args, "/noshortcuts");
                Install(Arg(args, "/dir") ?? DefaultDir, register, register, null);
                return 0;
            }
        }
        catch (Exception e)
        {
            if (!silent)
                MessageBox.Show(e.Message, Name, MessageBoxButtons.OK, MessageBoxIcon.Error);
            else
                Console.Error.WriteLine(e.Message);
            return 1;
        }
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
        Application.Run(new SetupForm());
        return 0;
    }
}

sealed class SetupForm : Form
{
    readonly TextBox folder = new TextBox();
    readonly Button browse = new Button();
    readonly CheckBox desktop = new CheckBox();
    readonly CheckBox launch = new CheckBox();
    readonly ProgressBar bar = new ProgressBar();
    readonly Label status = new Label();
    readonly Button go = new Button();
    readonly Button close = new Button();
    readonly BackgroundWorker worker = new BackgroundWorker();
    bool done;
    string installed;
    float scale = 1F;

    int S(int v) { return (int)Math.Round(v * scale); }

    public SetupForm()
    {
        // sizes below are for a 100% display and are multiplied by the display's scale here
        AutoScaleMode = AutoScaleMode.None;
        using (var g = CreateGraphics())
            scale = g.DpiX / 96F;
        Font = new Font("Segoe UI", 9F);
        Text = Setup.Name + " Setup";
        Icon = Icon.ExtractAssociatedIcon(Setup.Self);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        ClientSize = new Size(S(500), S(290));

        var title = new Label();
        title.Text = Setup.Name + " " + Setup.Version;
        title.Font = new Font("Segoe UI", 14F);
        title.SetBounds(S(20), S(16), S(460), S(30));

        var about = new Label();
        long mb = Setup.PayloadSize() / 1000000;
        about.Text = "Installs for your Windows account. Administrator rights are not needed.\n" +
                     "Disk space needed: about " + mb + " MB.";
        about.SetBounds(S(20), S(54), S(460), S(40));

        var where = new Label();
        where.Text = "Install to:";
        where.SetBounds(S(20), S(104), S(460), S(18));
        folder.Text = Setup.DefaultDir;
        folder.SetBounds(S(20), S(124), S(372), S(23));
        browse.Text = "Browse...";
        browse.SetBounds(S(400), S(123), S(80), S(25));
        browse.Click += Browse;

        desktop.Text = "Create a desktop shortcut";
        desktop.Checked = true;
        desktop.SetBounds(S(20), S(158), S(460), S(22));
        launch.Text = "Start " + Setup.Name + " when setup is finished";
        launch.Checked = true;
        launch.SetBounds(S(20), S(182), S(460), S(22));

        bar.SetBounds(S(20), S(214), S(460), S(14));
        status.SetBounds(S(20), S(232), S(460), S(18));

        go.Text = "Install";
        go.SetBounds(S(304), S(254), S(84), S(27));
        go.Click += Go;
        close.Text = "Cancel";
        close.SetBounds(S(396), S(254), S(84), S(27));
        close.Click += (s, e) => Close();
        AcceptButton = go;

        Controls.AddRange(new Control[] { title, about, where, folder, browse, desktop, launch, bar, status, go, close });
        ActiveControl = go;

        worker.WorkerReportsProgress = true;
        worker.DoWork += (s, e) =>
        {
            var a = (object[])e.Argument;
            Setup.Install((string)a[0], (bool)a[1], true, p => worker.ReportProgress(p));
        };
        worker.ProgressChanged += (s, e) =>
        {
            bar.Value = e.ProgressPercentage;
            status.Text = "Installing... " + e.ProgressPercentage + "%";
        };
        worker.RunWorkerCompleted += Finished;
        FormClosing += (s, e) => { if (worker.IsBusy) e.Cancel = true; };
    }

    void Browse(object sender, EventArgs e)
    {
        using (var d = new FolderBrowserDialog())
        {
            d.Description = "A folder named \"" + Setup.Name + "\" is made inside the folder you choose.";
            if (d.ShowDialog(this) == DialogResult.OK)
                folder.Text = Path.Combine(d.SelectedPath, Setup.Name);
        }
    }

    void Go(object sender, EventArgs e)
    {
        if (done)
        {
            if (launch.Checked)
            {
                var p = new ProcessStartInfo(Path.Combine(installed, Setup.Exe));
                p.WorkingDirectory = installed;
                Process.Start(p);
            }
            Close();
            return;
        }
        string dir;
        try
        {
            dir = Path.GetFullPath(folder.Text.Trim());
            // never unpack into a folder that already holds something else
            if (Directory.Exists(dir) && Directory.GetFileSystemEntries(dir).Length > 0 && !Setup.IsInstall(dir))
                dir = Path.Combine(dir, Setup.Name);
        }
        catch (Exception x)
        {
            MessageBox.Show(this, "That folder cannot be used.\n" + x.Message, Setup.Name, MessageBoxButtons.OK, MessageBoxIcon.Warning);
            return;
        }
        folder.Text = installed = dir;
        folder.Enabled = browse.Enabled = desktop.Enabled = go.Enabled = close.Enabled = false;
        status.Text = "Installing...";
        worker.RunWorkerAsync(new object[] { dir, desktop.Checked });
    }

    void Finished(object sender, RunWorkerCompletedEventArgs e)
    {
        close.Enabled = true;
        if (e.Error != null)
        {
            status.Text = "Setup did not finish.";
            string hint = e.Error is IOException || e.Error is UnauthorizedAccessException
                ? "\n\nIf the program is open, close it and try again." : "";
            MessageBox.Show(this, e.Error.Message + hint, Setup.Name, MessageBoxButtons.OK, MessageBoxIcon.Error);
            folder.Enabled = browse.Enabled = desktop.Enabled = go.Enabled = true;
            return;
        }
        done = true;
        bar.Value = 100;
        status.Text = "Installed.";
        go.Text = "Finish";
        go.Enabled = true;
        close.Visible = false;
    }
}
