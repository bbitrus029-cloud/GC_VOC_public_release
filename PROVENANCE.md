# Provenance

Original package preparation date: 2026-10-10.
Original source branch: main. Original source HEAD: b0bcb9dce2e778ae8f3f672cefc1decf544d0e4e.
Original source scope: one branch, six annotated freeze tags, 161 reachable commits, all reachable from main.

## Grouped sensor responses and public-schema adaptation

The grouped analysis was post hoc descriptive work after model freezing. On 2026-11-16 at 07:07:23 UTC,
the investigators fixed the method before they accessed the new grouped responses. They already knew the
cohort composition, all-cohort processing summaries and earlier modeling results. The historical execution
ran from 07:09:08 to 07:09:10 UTC that day. These times describe method and execution provenance.

| Historical authority | SHA-256 |
| --- | --- |
| Approved method | `8cac515cc252730118960dfdf10e4555f11a6ee8e4750c67913ec9bc8e18fd0b` |
| Executed settings | `c7aae52dd7ddcf68dcef1a439b16dee581b11880af4b631e008e3e54e6e1eab5` |
| Numerical source module | `6507f4d0497dae76693c21cd8faa9df491276e99e5a9b46eb021aec376ab8701` |
| Frozen execution record | `b4849dc38e82cdad3c4b0b16b85ff08b6c1f065e6ff2adc4f598c1298e4050cb` |
| Frozen aggregate CSV | `86dd710f0debb7f9479e6c9a3cd56a70b84b3481265583b348da7c4fd7e9a103` |

On 2026-12-02 the public adaptation used the 972-row retained index and opaque string IDs to align categories
with the released Pipeline A tensor. It reused the historical group masks, participant quantiles, channel/frame
order and CSV serialization. The packaged CSV was copied from the authenticated historical result. The public
calculation generates a separate CSV for comparison. Implementation, inputs and aggregate are identified in the
release manifest. The dated verification block records the public-schema and MiniRocket checks. [Manifest](RELEASE_MANIFEST.json) · [Verification](VERIFICATION.json)

The public base for this candidate is `3ac589caf9b9e9aa5277eb8ef06501ddb36a1265`, after the licensing commit
`ee26b2bafea41c973df079e7496178b9528a36aa`. Preparation and licensing statements below and in the original
verification blocks describe their respective historical snapshots. The local candidate awaits independent
review and the author's publication decision.

## Historical processing

The user executed history filtering. Actual sanitized history HEAD: 0d773f541ebc313ffd31dee48c53e3b9832ef781.
Every retained commit, tree, blob, message, annotated tag and relevant identity/timestamp field was
verified against authenticated preparation evidence. All 161 commits are retained, including those made
empty by payload removal; zero commits were pruned. Parent order and Git provenance timestamps are
preserved, identities are withheld, and no extra refs or unreachable backup objects remain.
The user created payload commit `82695e68c73e182470728ae4c8bd8fbc425f167d`, with this sanitized-history HEAD
as its sole parent. Its authenticated postcommit review verified 388 files totaling 103,075,170 bytes,
162 commits, six unchanged sanitized annotated tags and 993 reachable stored objects, with none unreachable.
The current licensing/documentation edits require a new user commit and subsequent verification of that commit.

Tool: git-filter-repo v2.47.0; upstream commit 6f79afc8c90c592a3052e6cc53c2ca8907515bca.
Unmodified standalone-script SHA-256: 67447413e273fc76809289111748870b6f6072f08b17efe94863a92d810b7d94.
Official source: https://raw.githubusercontent.com/newren/git-filter-repo/6f79afc8c90c592a3052e6cc53c2ca8907515bca/git-filter-repo.
The source repository is read-only. The destination has independent Git storage, no alternates, no shared
object files and no remote. No packages, global configuration or source refs were changed by the preparation agent.

An explicit historical path allowlist and content-bound callbacks retain scientific code, configurations,
frozen protocols and method/correction records. Historical data, outputs, logs, editor/agent settings, private
operational plans, rendering infrastructure and tabular test fixtures are excluded. Machine paths and contact
addresses are redacted. Author/committer/tagger identities are withheld in sanitized history. Scientific messages,
parent ordering and Git provenance timestamps are retained; the modeling protocol is byte-identical. Only the two exact collection-period date literals on line 23 of the preprocessing protocol are redacted; its scientific rules are unchanged. Source working-tree CRLF and Git-blob LF encodings were verified to differ only in line endings before privacy redaction.

Filtering changes commit identities and may invalidate signatures. No signatures were detected in the original
audited commits/tags. Sanitized history is not an untouched original. Git timestamps do not prove external
preregistration or absence of prior result access. Original hashes embedded in scientific records remain
references to original history and must be interpreted using the completed correspondence record.

## Original freeze anchors and verified sanitized counterparts

Annotated-tag object IDs identify tag objects; commit IDs identify their target revisions. They are not interchangeable.

| Original tag | Original annotated-tag object | Original commit | Sanitized tag | Sanitized annotated-tag object | Sanitized commit |
| --- | --- | --- | --- | --- | --- |
| preprocessing-prespecified | 6dddc7372898b57b3eb488a0adf4cef82f9258a6 | e3bc1a3db29555046724e95509a7b5b64135d7b0 | sanitized-preprocessing-prespecified | 053dc25a9b894bcd71fc1810875d5102321296b1 | 3fe99e2ea0b66b72cab31aa49dab66a201b22bc6 |
| preprocessing-frozen | 3ecfc26c443f335782a05e32f9c5998ad093f3fc | 622cb3664774b3940f7bcf092004cfff62d06822 | sanitized-preprocessing-frozen | a70ffe5bd543454bc418201fe1e424c8a3d7e67d | e4ee1bd802e30d392db9eb4cb55498019fd71037 |
| modeling-prespecified | 40ee1e84e990a7ae79895021e25d3e85e63c88ce | f0d8e3832c5a44bc45e4630c9536983e75ed24b1 | sanitized-modeling-prespecified | 05d08dd4bfa048a75b47dab65549dbdf47f31985 | 9f61e2fa16fe27595a342852af722549924c5d63 |
| data-split-locked | 7c2e933473d6c19f8151ce0484127ef1f0399a4a | 81a0e76fc4df28dddddcd8d65bf0a4eca6bc9765 | sanitized-data-split-locked | 784817fdd7ec71cd1f423783f524154f03a8c931 | 27b192e8ce9ca264120b1ceb5f43d64c287e6bda |
| best-model-selected | 320e3480e3d876f485bbcf21d62f79e3fc7fc2fc | 8a9a609e854c7628fba58627369f061d9aa51dd8 | sanitized-best-model-selected | a43ef6fabac69d41d58d74883bc4bc66d75def80 | 481c5f7c5db933b4b756bf11c8032e8267c29a3b |
| modeling-frozen | 59a30bd7629fcde5dc81bb96411f076e38b31161 | 5112f80b8468d62c4f3bf630e06b2b14da78b467 | sanitized-modeling-frozen | ba75dcbc55edd71bfa006e4a03a9a16ff9a68baa | f69019d9b7edd96f18a55c6bf98e10dbdfd83802 |

## Original payload and licensing snapshot (2026-10-10)

Sanitized current payloads were added in the completed user-executed preparation commit identified above.
All 14 ignored model files were separately exported from authenticated source files; they did not arrive
through cloning. Dataset IDs and positional membership were transformed consistently without refitting,
new explanation generation, calibration fitting, threshold selection or new scientific analyses.
Existing participant predictions remain separate from new, in-memory-only inference verification.

RUNTIME_VERSIONS.json records installed inference versions. RELEASE_MANIFEST.json accounts for the current
candidate files. VERIFICATION.json records actual checks and limitations. Existing supplementary numerical
packages were checked against their source manifests; their original scientific classifications and diagnostic
findings are retained. Operational manifests and rendered reports are not distributed.

Actual filtered-history content, refs, metadata and object-store cleanup have been verified at the history HEAD above.
The original payload's actual committed scope and private-material exclusion passed postcommit review.
The researcher has now confirmed sharing permission/rights for the existing approved deidentified participant data
and fitted models, and selected Apache-2.0 for original software/configurations/technical documentation and all
14 fitted artifacts, plus CC-BY-4.0 for approved datasets and numerical results. This is researcher confirmation,
not independent inspection of institutional or participant-consent documents. LICENSING.md defines the scopes.
This administrative update is prepared locally on 2026-10-10; the new ordinary licensing commit and its
postcommit scope verification remain pending. Publication/upload and hosting/release/DOI configuration are deferred.
No future licensing commit hash is invented here; later verification binds its actual identity without an amend.
No original Git directory, bundle, audit workspace or identifier secret is part of the public allowlist.
Earlier preparation downloaded a public upstream history-filter tool. This licensing update retrieved only public
license texts and upstream legal/version/provenance resources; no project content was sent to a network service.

Applicable upstream notices and citations remain in retained files and THIRD_PARTY_NOTICES.md. The user's license
selection and sharing confirmation are recorded without inventing author identities, copyright ownership,
independent ethics/legal approval, a repository URL, publication date or DOI. Prior private reports remain
immutable historical evidence; their earlier pending statuses do not override this recorded current decision.

## Complete original-to-public commit correspondence

All 161 pairs are listed in preserved topological order. Pruned commits: zero.
The same minimal mapping and retained scientific-file hashes are machine-readable in VERIFICATION.json.

| Original commit | Sanitized public commit |
| --- | --- |
| 2c6113b00e1200f981d3bb7434205757c566c8dd | f3075b2be751a54ec2ce325c81107b1c4e6e7cdc |
| e3bc1a3db29555046724e95509a7b5b64135d7b0 | 3fe99e2ea0b66b72cab31aa49dab66a201b22bc6 |
| eb746897aeaf04fa2e592bbe10d61e4ae3608135 | c6fecddaa842a3fdc796b9158e9cabfee33104af |
| be5cf09cff89ec85f135fc672bdd8f8bb50f89dd | f6ce922f5df98d4e8e647bf0b34b0f49be37146e |
| cb4b85cc1c57f3a3e11a27fd149033b01b592378 | 49dd6440d9f4832f31c517160201c8d011c3aa58 |
| 45b8204591c963d50ddf9aede0ba60ac040840a5 | 8eb8472ce1c1579888322e635cb1f2faad42dfd3 |
| 2fe4758d4cb919bd358721336f5919bc3143bcf2 | 35b4600689ffccfa1a90efeb44f726c72f9a22ef |
| 491041b50391d9ad0d2fb4819560af35b7be2084 | 6f22254674baee177e2748855f1efe6753c44e1e |
| 421254714d7af7ba4466e1424bb443f26270d464 | adf9c1c916f31d76d4d9aba72143e67fbbb0a7ac |
| 595d7db1525560e5e2e61936a222a71abbfe2762 | e17fa8de8422c39db173fdcbb19e42f098d2138a |
| 0902cca4f891d681c286eba54e737dbc0d75a5fe | d1fb5d5f1534de685e9b2ebfb3ed2cd3dc0bf408 |
| 4119a9fe6c99add4ac3d598b9b55cf0b0ac356ed | 2908d6ff48d5b201b6ac7b97bad479f0cf0e6150 |
| 683e79a15bc2688b86dcf462a6124fc8696e18d6 | 372af55125b7b9f75c15275a83f9fef5b7879b62 |
| 15b5179ac2a465962c6e9542cf0399c17a028b47 | 3059381908e930ff4fa46db69687a7b9a8cbb349 |
| a1600896135070c33cc2f77e6e00578bb264e365 | 2d1f304aa1dac0b1651637bea05b8969eed3e244 |
| afd6b0c97b5f7d8e2df891924b59059dc81e0d34 | 4d24c635ae448e9e5878a0a5a4cbf274346f3f50 |
| 337214fb6d7ef3c3a836cfb92cb5f75b1dcc9785 | 57a3d7639614fce01558115f89948a1b32370ae8 |
| 8e092fabf9838498c8d452d244e57701b2c54806 | dc3d5ff18638a558535b0969e433f5fa63b8cecd |
| 92b015fb8c9f7d29d117becdadf533aed6189e2e | 6074b3817cddd39c8e6ab29f8ffb14a0814063d1 |
| 2fa607d564b79508c1e22cce91e007860371ecc7 | fe0373a91a899fe02fa9d34e8b014b456eb64cb9 |
| 650ce0e12c5f638f324ddad18f36812b14bc90ee | a1d45166d34b3660f7e3d3df76fe83ef3b6ae413 |
| 622cb3664774b3940f7bcf092004cfff62d06822 | e4ee1bd802e30d392db9eb4cb55498019fd71037 |
| f748c6d8becd85cc663f93d3456e6007e706be80 | afa6028784ada13318a015a1529fc616ca7a037d |
| 20269791ab27d201e935564e81065ff78d75315c | 40795d88123af9151dcfc732fc17b6f9e2fba62e |
| f0d8e3832c5a44bc45e4630c9536983e75ed24b1 | 9f61e2fa16fe27595a342852af722549924c5d63 |
| a2af64e86d01211624d5ec2d50b3e747a32375e0 | 8cd45c4f87eeafbfc10442525f23b87beb9c7787 |
| 37e980ffe842eed363b920cbf11b39cc28e81aee | 1c3e310bf3d038857c7f12acba7870c58bee7b5d |
| 5dd0b287969183f2746dff0a6ff4765e4fc8da0a | 045862731c1e072a6c7718c216c62a3465ef288c |
| fa18487aec0a7daecd6528fc4a1bc92c5d755c53 | 37a5401d04e4a18860d75955c476eaefe2253e3c |
| 81a0e76fc4df28dddddcd8d65bf0a4eca6bc9765 | 27b192e8ce9ca264120b1ceb5f43d64c287e6bda |
| 476682b84c55f219a538a48366d7a3f1edc70128 | be0bd07fcd04dde19b7bf1526f3aaa560c6eefa7 |
| 788fbdaf9c3aaf0f5e1c3487a4ba8361b27ac4c8 | 625b9380ded3ed7f1cd0a1db4bb542a6a52c94bd |
| dc862c82e97a2028fa3bc00389e4ed26cf7e6bd3 | 19c255f6210e5270ad6f310f9ef23747a101d233 |
| 9eb680e3d972b247c375e9126b66dd51543d6442 | 0930edda4d9198b53ca8102af0206ef4cb447a7b |
| b05ab642ebb06d1b4fb85fac4c95612492ed34a5 | 1bea6c261e5ad98680c3c88665c593d1aaf6de38 |
| 6b6626d2ac37911f51f16d10d91b9ed137d7e5d4 | a0c20687cd2ef7eb239309d993fb8d43053684a4 |
| 5af2cc58586d53a547aad8964c410feccb23b9b9 | 5d89118091b97449cb55b3e4ce0ae6cfdf71157f |
| c5dcbcb6a5e5cb8cba1c3ca2de423e925dab8578 | 516c99f7be6eb5df2c9424688aa4bed605d05eb3 |
| 551c2cfb0a70371412410f1d25432cf48b2e724c | 2fb9f6c9d8a48fc281e97ca406761db02610517f |
| 4984f1903850375f399b7979c0dcdaa85b0a9652 | c31303ffe9fdd86bb364b30bd2558564275b5f7c |
| c092a4206c03cc192f329cf4368165a0de969f9d | 3b4dd61b9c04df0b9584930bc2a2352c130e4b7e |
| 8a9a609e854c7628fba58627369f061d9aa51dd8 | 481c5f7c5db933b4b756bf11c8032e8267c29a3b |
| 03f4126ec356a4facc17b05ab7b302cb339f0bb5 | a19a30f5c375ebc7ef74549f0f1a709a8171353d |
| 47aef60d3af918376d1f07b6c5d584c156472583 | e63da5e187c21d69c3428295e5fbf2eaaee61f79 |
| 09538ab9780f5fbfe4f9263c350c952716b612a6 | a144503ae820a6f272a5953f6a46ac1532f9b2bb |
| 1965750c7664665bb090f69bff3dbe50afa228d7 | b7293281f157f07084a8c05a12dd93032add75de |
| 3e823ce29755490eb9517b42cbeda6b00765dab2 | f923d277ac93bdddecc44d07c53959088dfa5211 |
| 82e351672fb9ee6bb6380bf4949644e67eefe040 | 17ef05cef979f075bc80d418037c236361d0132f |
| 73b3baf974bced3cc0bfe021a9abe61a64ce627b | 730c4f66fdb18b11de2e89963abb03e828f2230c |
| 20d1f0d499fe468ac5d1a4dcefd45d5a43de9046 | 77dde1c6ed9ac441dbb96cf7c3cb99e2402a5f50 |
| d20dcc60b28382a926101c9e1b953a3ca224a17d | 59bd2edec744eeaab8cd5b46461cc5fffc514c68 |
| 7d93d806633bc2b8049a3b7ba233fa277bb98f2d | 7a9fdefb14a40d4668f8c9740bf6ec77f6594f00 |
| 5112f80b8468d62c4f3bf630e06b2b14da78b467 | f69019d9b7edd96f18a55c6bf98e10dbdfd83802 |
| 07ca47d8504e6c6a892d9ca0db6e1e93c3202340 | b9240cade8941bf0fed862ac3b2077f32892e143 |
| ae32a245712e20e7a3523f20546e708813502b95 | a8ab9608f968e745ad58e99de22a9023a880e36f |
| f86807bbad2de89669037d7a4fe5308fb1dce84a | 189f549d02880898e01a7c4f2940c40a1a0ed1ac |
| 5e480f11992a2ae81eab529896ad3aa55f4d4d17 | 5a3ca9761f31354819defea527cf3879ab0b7027 |
| 73dd2bcd69aac3939890fa7ca01e995472a7a390 | c227b152386d6f86398896c420cce57e66964700 |
| 1bbd55e67b3b353580bc7de3f06e997f9cb79d7c | 1d093a90f6235521ea37c2378cf18cbb6c1df4f9 |
| beacefdeae3acff656d49d41f075060b5a08f293 | 3ec0eb6ddc84c73db381b57fca4924026916a25d |
| abf2f99330623d4043ff97eacb6f454812d0839a | 320dd509a15ced6ffcf34777b860a09d830d3d41 |
| 2d89ba678d2efbd8bc87ea9efcdb0f31295760ef | da0c64df7c4383526392d4719c0b25923a8c9c64 |
| 6764881a4dbe1c3738e1f86f615c26ee6aa7172f | ad7f22d4e6c5705cd8805b1b058dafd22ef7c27f |
| 635bec67ddc60013fcc3611f705d5bbf2412c62a | 45c13cd7ace75a347152277021327d1f5aa08c18 |
| 0b66184fcadc5d10a791af5096bba866b63dd6e9 | 60ab4639852d08069b85638769dfb0d94acec9af |
| eb194a7f96e0af96f9c9b58031b69011f814c0c9 | 7d819a7f3acae2fe01a4cfe2b47c9c766acf6f05 |
| cbb87b0380d7129798002ff4ea8b869c4b786582 | 503f5cabec78fe5e024e3ae5ab81c7a22d72f84b |
| 3c0ff6b3b40460a2c340ad3193222ee54979109d | 7aa02872bf35642de15c0f31601d6badf1921c5e |
| 2e08e8fb89d99bb62cca2e5204a13ff09e47d432 | b1827b6955bc2a054ac7cd304a13a89e01fee090 |
| d19dcbdb7bd9ef20c8534cca0a87384ed1c6fa9f | 41348a8b11a318c9ca90125c74ecfd52cf2a12b1 |
| 2eb4023cb6d54fabc5baee97e5cb5e0b7d27d7f6 | d50f6ee6b887efe83cb8d9c66f4c124177d1a5c1 |
| ee042999ebd93eefd393fe6446145f8cbf6b75c0 | 932d233b7b924e8e152a8149ab2b7aeda16032eb |
| 73807ae9b941320aff822a5e53bd11b57b3a310d | 0ef3cc6e6168f4f32ed57e093ea19be6fd3773f1 |
| aa76e5906ee2feb052e29b2ab9a6a65f4b837829 | 8a6534450b431d9c625a9f8d3f259f3e4bf48252 |
| 1d83286b1f9322190094a5b04c73923a1c2e489b | 2185333e7468a7bba558e5aca9711aeb832f4c68 |
| ea1e671e69271aa8d6c3367bef4e4eb7b26f18c7 | f1c379be6bd9acf9ea616a575ac8aa8c777d2cdc |
| c55b52e7ed51933771ed8006934eeab5b75d7d49 | 7059ec08f7f2ddb0636609962d393c467e749346 |
| e52b43606ac13b1cb10401691172822a67b1cc47 | e35beaef012212e5edef7e2f64f5389d425106ee |
| b4a26203fd6678619323ecf16fed5448c770f0b9 | d4a4bc1b069e04d15d0029150c65c0755da3358f |
| 114caac47375ac20e791af372a3eefc20c0739f2 | 022ac75fa76d3bce11924db566aa39f400a2f52b |
| 77a5d8fdf0483f63d0bcdcc53c6b77a757133266 | d9be3f1950ee6b3a791a6af274c453ca617eb5d6 |
| 6cb752937effd5b424db75998e68b2f53432971a | 3f41d4045d1efb79f00fb1de4ecc0a5cc969afcf |
| 87325c4cfa703c92429c71e72d2a6afb1bea1d1a | 59fc3acb46e527396020af110b6e058b16be155a |
| b524f11a55f99328d3fc26997620547d7b6e2f24 | 0ddaed6505b54311e6105af5fd5fd447515c1f1e |
| 3478442b26bf42e7963b61916d8ac6180984ebbc | baf4bb92467f86ab15e6dcdf5935006f0bdb3141 |
| 8f27b188a7d38abe83829392391abb48f9e1615c | 722890aad86cd8ecdf72eb11d49d80d21114f97d |
| d00820e337f61b79f0bbb5927c0a2fb8f89332d4 | ec75ed7ac80eef1b8a06f307b954b44c95d35483 |
| 98f1b33d9beead54311fd84065b9344d27d7addd | 645496149670cab87ef87999f2039ca2629a1a04 |
| 5455aa556c6a872410f6cddbd15dd0b48ae5de36 | 98c0feeac251155876f820c9d86f336794357f35 |
| 9906e9a845f18136e8328d9f4d8136c432668cdd | 768bb2695ece021ded3fc4e0afc87df03dd70359 |
| 8c44846477c250a03380eda24a5c99ab63294426 | 8b9ea91d6537c059c413eec6e25f0117e8e9a9ca |
| 098d6d5d65d9fb935fa97a30d1353a9694a0dc3a | 3c60f9fc3e9bb7e8b3bd369fe10d5eae9d8a3cd6 |
| 1e9eb475d5655356cacc3afba7013c5102dd2255 | 698f68b52f277563046aacac797a26df398a717b |
| a5a1396149f005eb81d60bc117c88a496300a9c2 | 6408974765fbfd2d45c14910a828858a3c5dd903 |
| 768129c1e3009ffcc8baf4a30a4cc8b7f833318e | 2af2a900bee7f5f6f92491ff629afb7132fc994e |
| f9a1846e2d1012d8160a9fa089c28e495a858c25 | 47d6664efdc65f767a9d565880e2d7b3add035b1 |
| 0b4386a22d838c1f4d5aab29eca3e57031695405 | dd9dc14c0f4da125e814511518c13b6c88c27947 |
| c9b1d7c2f771ffbfad98f690ab50e77ac29ee399 | 16c1f93edd834daecbb87089ec208e9828b3f74d |
| df833b6a1da0b44736d48a14e7e57ad7e096fa34 | 799d0dd74d285e22e54cb7c310b0154351856b44 |
| fe036c95b609b92b9ed93b9b9facf20ddfd64d0b | b2669131b07d4903b31d8b561db2cc217416c577 |
| e51250ba4ed38f02c85a3f1cb2eab53b17909b0d | 154036a3419d56703aa7d1bb3e78f657e4d16027 |
| 84dd6b6b59297390a9626cefb87a5c98e9cd1cde | 3eb4ca5695c6c4e1a48e6a176ba0c7cd9c41fcf1 |
| b15f80533d7d2653790fecffb0c84563fd382606 | 2684da1a7aa5aa5f431ea5b78a8bf8909c2c06dd |
| 99afe0ced007939fbc87dc1c5963c532234dbf42 | f6a686b24016c88af824552440c152ddf5d7767b |
| 967274b7197eac24fcdff12ec6e3d85681f8399d | 277986c0be0c73be42d41f6cd26e0abeafb8c8e1 |
| 7c3247e08bd0daf78420051692761e8dd21535c0 | bf0e00d66614df2d125eb3df16fbbb0b1d49a08a |
| 3d84ae66f85bb1a293fbb2b4e7001a0cdde4211c | cf61825d909880b8275167e40471b19369d62799 |
| b6941e4c5ff2c22555e41dd514b5b6de9b939ce3 | 6543ac75627068981b603460022ca7d59c473f5f |
| 26a7bb1ec60e01f2e93007b2e0697120047a3704 | df62bf0e32a584cfc1201625070df4251dac3226 |
| f1ef579fc29106c9f406099ed82c576c716826fc | 873001e49e61eb69a3a78d37487d13a47ec5dbd9 |
| 90a3530e2c9f47295d11d5a5d8f73087ebce2c26 | 9429097e64e27aa5121525918dc8b04831354aa1 |
| e6d7bd4b15bf90ea2b1a05d14f5e2d948bc14748 | e5f1af920a795a33cc8353044823e1c39f261a67 |
| e9b0acff5214bb52d1c20808d4bcb74659b83e90 | 370ff8dcba1860ff079fc7f9f0a6a6c9462e58e6 |
| f49215e2db9b897192ca971cee4e7387049f6bb7 | addef80fe6ac659c028a63e75a21dea85809ddc5 |
| 2a04422d0cd02757e6a08c9852923f99775ea7d9 | 32eb8b1bd0f4d9b10b9ec56da245b44dfb415529 |
| 929a506ff777f5a968fbda4e9b8ec30e8e3a11db | c3945bd5cd3dff1cbf72630d7a1b400dcd5eea41 |
| 9a0449d9e95be2832cd64576ed103b75bb872b5b | 84bd35a6305a072d8fd1d9fcbb626a0796742be5 |
| 26d6c60b37b65521a48b4d674e085abee64483fa | 0f505cfc5bb844097b72f7d157d02f540c4eb65f |
| 72308646eaec9224f83bab1678972d4afe670bf1 | 284efac94d8605e1b590bb1b74aeb9bacadbf999 |
| 8c45a1f00af0ac2ede3063f0c06db7f35333ace4 | d5780a355d3930abc3762f721dc8904ee64702ee |
| c697178ea9b71e66ae78e5be1feed3ba1bcc25b0 | a97d31fb9f35b4153deaa2d5e46f08dc0c466163 |
| bf2378f3f7ec10dfd369276af92abf491815e0ff | be3b267a13996b62a42d5151394c58d398428d50 |
| afe81c0c07dbf63495f63ff5e05a91d3d769dde0 | bca776a89e2fd1896a388a7a08c686e468f3ff82 |
| d3a016d6075b43abea483c3b546ddccc24e19458 | 52481c6e4e052ab5bc3331ec507ef7b5d9eab307 |
| dc814016415e64f7b48f30e78de2ad1a12d1e3dc | c1dd6d80ea84cb353f182f5aa2e84aeb0a844cfc |
| 46534328848af0b4a30b7f0f66d5b546690fc913 | 93e64782af2dc777156958b44b4aaee2c18fa87d |
| c19eed9b26cd780d04c7b4dd18809cf08f47d02f | f522258afeea2386d5162a0d78fb1f85e9d2c3cc |
| bcc3827ddc2b3b163053b27dd9cb32d1b858e538 | 2e74a4c09d747c3bb7046e479f7963999177560a |
| 2b77de7dfd27c61a76a269f70ce7cdaed26cca14 | 4079e6a0e884396be96c8a352db30de4f271a5e9 |
| e27a453279fc61d45128db36e12ceacfeaf9d854 | ea701aa796c3ef943c28eaccc35543b4934ff067 |
| 2067b4f095e5581b49e08e75ea88790012f02a2a | 0d15cca7caf7c32fa63a06ff6a538f3e1fa4c0e3 |
| eeb56f1ed0ffe1d336629450155b49e974aaa7b4 | 2b88a78a59de521b56d3f36823869e7343ba79e3 |
| 92b4ad3869d3f574dcc06c756d6a332979ca735e | 58526223747393197aa388cea9a3aaaa47be208c |
| 1d3a20744cf05f7d06bc1b615f2faa6d81696c8e | f593de28d33b662677efeee1b75e54cbb3548b4b |
| de50024f6db423cc891dbd3371021e48303fe123 | 4b76cccf1b6def9311e4b450f5b50a2905cb3c09 |
| c2c5b5e372d9f6a86b7ac1d141a20199a2588701 | 604f5582798dfd0ffbaf6b0d871701f2b6c44dd3 |
| a2e6c9595010c12f2dc5e0d3c0d7eb1031d1584a | 5d72d33eb2b660c862859585fa5ea026e5eaed77 |
| 214e5d2f49558e001dc269cf31add8d49ee4c9b4 | c05d0a381fb1593b829f90e586cf44a6f636d4db |
| 09f88fe48361b41d1469512145853d0b71db9126 | 94ed75e4cc41cd66d7107dd709f299440c018e98 |
| 0da092c936825778254d33723006821dae5b41f2 | 8d2257978ac7a22f6d10aeb1c2b2747e051d6489 |
| 57c18430b9e5c977edc4a1bc77f3e4166847d5f3 | 4b7c142c5e7466c97c2e93869c7dd14820b3b5ea |
| 823b45731452f6cb523b6cf909b63609be4f8e61 | 75d495824aa1a9e599baf4c42252a9935e442ee6 |
| 279b7598b3862e6599d1cf5020e85bed550d2b69 | ab81634b5fb8446c588ae0a9b591968801c0d61a |
| 69f937eb8de1d8b5a108d7418fcf0c380d1acd92 | 3fa9b6803010bee6b02439ec07b8b114451e75d1 |
| 7df0e7838648d26b1a145128c81cba0292e91823 | 15c054b468f430ab93d49d1fe75058620afc0e1c |
| ffaed21f04b3c9ecdfcb99e17f98977a142676ec | 0226254dae010b1744d2b18d792a767a887db9e1 |
| fd64d6d38c1ab8aef41188e42a0ac0c2f6bfd7db | 80b87505422aa3b78fabaf8df9e31693d9dcc9a0 |
| 3e78b7e4d624a1ea25f36e8d70e8e749a9917dc5 | 8580359d4d5e87abbed066c20c31254e59bf596c |
| 6a32ba3a50607386ff49ca8689357d608e866c0e | 4d4d47f47098605d2273244db945768e2d449370 |
| a19c6d8e9fd4e4b7fafa55f7d78f1247f3df7e80 | 4622765f77b1feebccf519e0ec2266129fe150cf |
| a8a65a56119d4d57142b8a4de0afc9cf98e44fd5 | 8a189e6243b3d44f86879179fb170728b9746a35 |
| 699883c3fcd28c5390563c64399c2f8ab1a8e6ea | 25c9ca25db467caed52d36fdd28e4bfdb37b1590 |
| 24abfb4a5477c69e00579c8eec5c0f915ef99239 | ea544f5accc4d3dab6f1f94eb777d20c15e0a795 |
| f0507c9556e9613c171244808612d04fe2b39060 | f2502f9289ca53f44a4247782b7ad8c152129e18 |
| f46ee60138ea9db38d569cb24d0227cfe089c13c | f567c5ccca88470b22f53a0894c01f867cfb4798 |
| dafbbb66295d0a46c06a7603316e100891dab2bb | 756db865930b6d230d6533bda0e6924ce26cd221 |
| a4c1f8c36eb142a0e9ef1a9998eb9634fb2e105f | 2d8adf8f7117fbc4298fe5294489dc9586a9309c |
| c470d1741f1f4dec2f27e5448271986d43ce46df | d2ca2d5f398697b829c12ebd50df86c5a768a01b |
| ac27564ec8b889be9c044e4693abdf730693ca4d | 54024372503ffb869c0edf9fbf7ea1518cfcfdb9 |
| 8b66a1c23fddc554dd5daf4d6398b90d48038aea | cf9a30e3ec50f3804a541f16cf11ee0e472c4a06 |
| b0bcb9dce2e778ae8f3f672cefc1decf544d0e4e | 0d773f541ebc313ffd31dee48c53e3b9832ef781 |
